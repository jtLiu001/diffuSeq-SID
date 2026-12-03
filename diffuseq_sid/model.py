"""Current DiffuSeq-SID denoiser and Gaussian diffusion primitives."""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

import numpy as np
import torch
from torch import Tensor, nn
from transformers.models.bert.configuration_bert import BertConfig
from transformers.models.bert.modeling_bert import BertEncoder


class SidEmbeddingPair(NamedTuple):
    history: Tensor
    target: Tensor


class IndependentSidEmbedding(nn.Module):
    def __init__(self, codebook_size: int, n_layers: int, embedding_dim: int, n_items: int):
        super().__init__()
        self.codebook_size = codebook_size
        self.n_layers = n_layers
        self.sem_ids_dim = n_layers + 1
        self.embedding_dim = embedding_dim
        sizes = [codebook_size] * n_layers + [n_items]
        self.embeddings = nn.ModuleList([nn.Embedding(size, embedding_dim) for size in sizes])

    def codebooks(self):
        return [embedding.weight for embedding in self.embeddings]

    def forward_ids(self, sem_ids: Tensor, token_type_ids: Tensor) -> Tensor:
        codebooks = self.codebooks()
        output = sem_ids.new_zeros(
            (*sem_ids.shape, self.embedding_dim), dtype=codebooks[0].dtype
        )
        for level, codebook in enumerate(codebooks):
            mask = token_type_ids == level
            ids = sem_ids[mask]
            if ids.numel():
                safe_ids = ids.clamp_min(0)
                if (safe_ids >= codebook.shape[0]).any():
                    raise ValueError(f"Out-of-range SID token at level {level}")
                values = codebook[safe_ids] * (ids >= 0).unsqueeze(-1)
                output[mask] = values
        return output

    def forward_batch(self, batch) -> SidEmbeddingPair:
        batch_size, history_width = batch.sem_ids.shape
        width = self.sem_ids_dim
        history_length = history_width // width
        history = self.forward_ids(batch.sem_ids, batch.token_type_ids).reshape(
            batch_size, history_length, width, self.embedding_dim
        )
        history = history * batch.seq_mask.reshape(batch_size, history_length, width).unsqueeze(-1)
        target = self.forward_ids(batch.sem_ids_fut, batch.token_type_ids_fut)
        return SidEmbeddingPair(history=history, target=target)


def timestep_embedding(timesteps: Tensor, dim: int, max_period: int = 10000) -> Tensor:
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps.float()[:, None] * frequencies[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class DiffusionSidModel(nn.Module):
    """Bidirectional clean-representation denoiser with optional reveal markers."""

    def __init__(
        self,
        n_items: int,
        codebook_size: int,
        n_layers: int = 3,
        embedding_dim: int = 128,
        max_history_length: int = 20,
        hidden_t_dim: int = 128,
        hidden_size: int = 256,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 4,
        intermediate_size: int = 1024,
        dropout: float = 0.1,
        reveal_condition: bool = True,
    ) -> None:
        super().__init__()
        self.zero_target_input = False
        self.target_input_scale = 1.0
        self.reveal_condition = reveal_condition
        self.n_layers = n_layers
        self.sem_ids_dim = n_layers + 1
        self.embedding_dim = embedding_dim
        self.hidden_t_dim = hidden_t_dim
        self.sid_embedding = IndependentSidEmbedding(
            codebook_size, n_layers, embedding_dim, n_items
        )
        time_embed_dim = hidden_t_dim * 4
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_t_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, hidden_size),
        )
        self.input_up_proj = nn.Sequential(
            nn.Linear(embedding_dim, hidden_size), nn.Tanh(), nn.Linear(hidden_size, hidden_size)
        )
        self.output_down_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, embedding_dim)
        )
        max_positions = (max_history_length + 1) * self.sem_ids_dim
        self.position_embeddings = nn.Embedding(max_positions, hidden_size)
        self.level_embeddings = nn.Embedding(self.sem_ids_dim, hidden_size)
        self.reveal_embedding = (
            nn.Parameter(torch.zeros(hidden_size)) if reveal_condition else None
        )
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        config = BertConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            max_position_embeddings=max_positions,
        )
        config._attn_implementation = "eager"
        self.input_transformers = BertEncoder(config)

    def embed_history_target(self, batch):
        return self.sid_embedding.forward_batch(batch)

    def forward(
        self,
        batch,
        target_xt: Tensor,
        timesteps: Tensor,
        reveal_mask: Optional[Tensor] = None,
    ) -> Tensor:
        pair = self.embed_history_target(batch)
        batch_size, history_length, width, dim = pair.history.shape
        if target_xt.shape != (batch_size, width, dim):
            raise ValueError(
                f"Expected target [{batch_size}, {width}, {dim}], got {tuple(target_xt.shape)}"
            )
        if reveal_mask is not None:
            if not self.reveal_condition:
                raise ValueError("reveal_mask requires reveal_condition=True")
            if tuple(reveal_mask.shape) != (batch_size, width):
                raise ValueError("Invalid reveal_mask shape")
            if reveal_mask.dtype != torch.bool:
                raise TypeError("reveal_mask must be boolean")
        history = pair.history.reshape(batch_size, history_length * width, dim)
        if self.zero_target_input:
            target_xt = torch.zeros_like(target_xt)
        hidden = torch.cat([history, target_xt], dim=1)
        hidden = self.input_up_proj(hidden)
        if reveal_mask is not None:
            marker = reveal_mask.unsqueeze(-1).to(hidden.dtype) * self.reveal_embedding
            hidden = hidden + torch.cat(
                [hidden.new_zeros(batch_size, history_length * width, hidden.shape[-1]), marker],
                dim=1,
            )
        sequence_length = hidden.shape[1]
        positions = torch.arange(sequence_length, device=hidden.device)
        history_levels = batch.token_type_ids.reshape(batch_size, history_length * width)
        levels = torch.cat([history_levels, batch.token_type_ids_fut], dim=1)
        time_hidden = self.time_embed(timestep_embedding(timesteps, self.hidden_t_dim))
        hidden = hidden + self.position_embeddings(positions)[None] + self.level_embeddings(levels)
        hidden = hidden + time_hidden[:, None, :]
        hidden = self.dropout(self.LayerNorm(hidden))
        history_width = history_length * width
        history_mask = batch.seq_mask.reshape(batch_size, history_width)
        attention_mask = torch.cat(
            [history_mask, torch.ones(batch_size, width, dtype=torch.bool, device=hidden.device)],
            dim=1,
        )
        extended_mask = (1.0 - attention_mask[:, None, None, :].float()) * torch.finfo(hidden.dtype).min
        encoded = self.input_transformers(hidden, attention_mask=extended_mask).last_hidden_state
        output = self.output_down_proj(encoded).type_as(target_xt)
        return output[:, -width:]


class GaussianSidDiffusion:
    def __init__(
        self,
        diffusion_steps: int = 32,
        noise_schedule: str = "trunc_lin",
        rescale_timesteps: bool = True,
    ) -> None:
        if noise_schedule not in ("sqrt", "trunc_lin"):
            raise ValueError("Supported schedules are sqrt and trunc_lin")
        self.num_timesteps = diffusion_steps
        self.rescale_timesteps = rescale_timesteps
        self.noise_schedule = noise_schedule
        if noise_schedule == "sqrt":
            self.betas = self._betas_for_alpha_bar(
                diffusion_steps, lambda t: 1 - np.sqrt(t + 0.0001)
            )
        else:
            scale = 1000.0 / diffusion_steps
            beta_start = scale * 0.0001 + 0.01
            beta_end = scale * 0.02 + 0.01
            if beta_end > 1:
                beta_end = scale * 0.001 + 0.01
            self.betas = np.linspace(beta_start, beta_end, diffusion_steps, dtype=np.float64)
        alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)

    @staticmethod
    def _betas_for_alpha_bar(num_steps: int, alpha_bar, max_beta: float = 0.999) -> np.ndarray:
        betas = []
        for i in range(num_steps):
            t1 = i / num_steps
            t2 = (i + 1) / num_steps
            betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
        return np.asarray(betas, dtype=np.float64)

    @staticmethod
    def _extract(array: np.ndarray, timesteps: Tensor, shape: torch.Size) -> Tensor:
        values = torch.from_numpy(array).to(device=timesteps.device)[timesteps].float()
        while values.ndim < len(shape):
            values = values[..., None]
        return values.expand(shape)

    def _scale_timesteps(self, timesteps: Tensor) -> Tensor:
        if self.rescale_timesteps:
            return timesteps.float() * (1000.0 / self.num_timesteps)
        return timesteps

    def q_sample(self, x_start: Tensor, timesteps: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            self._extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape) * x_start
            + self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape) * noise
        )

    def ddim_next(
        self,
        x: Tensor,
        pred_xstart: Tensor,
        timesteps: Tensor,
        next_timesteps: Optional[Tensor],
    ) -> Tensor:
        if next_timesteps is None:
            return pred_xstart
        eps = (
            self._extract(1.0 / np.sqrt(self.alphas_cumprod), timesteps, x.shape) * x
            - pred_xstart
        ) / self._extract(np.sqrt(1.0 / self.alphas_cumprod - 1), timesteps, x.shape)
        alpha_bar_next = self._extract(self.alphas_cumprod, next_timesteps, x.shape)
        return pred_xstart * torch.sqrt(alpha_bar_next) + torch.sqrt(1 - alpha_bar_next) * eps
