"""Additive legal-item scoring and the ordinary complete DDIM chain."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F


def joint_item_logits(model, cached_ids: Tensor, representations: Tensor, score: str = "dot") -> Tensor:
    """One score per legal item; scores remain additive across SID positions."""
    if representations.ndim != 3:
        raise ValueError("representations must be [batch, SID width, embedding dim]")
    if cached_ids.ndim != 2 or cached_ids.shape[1] != representations.shape[1]:
        raise ValueError("cached_ids must be [legal items, SID width]")
    logits = representations.new_zeros(representations.shape[0], cached_ids.shape[0])
    for level, codebook in enumerate(model.sid_embedding.codebooks()):
        left = representations[:, level]
        if score == "dot":
            level_logits = left @ codebook.transpose(0, 1)
        elif score == "distance":
            level_logits = -(
                left.square().sum(dim=-1, keepdim=True)
                + codebook.square().sum(dim=-1)[None]
                - 2 * left @ codebook.transpose(0, 1)
            )
        else:
            raise ValueError(f"Unknown joint item score: {score}")
        logits = logits + level_logits.gather(
            1, cached_ids[:, level][None].expand(representations.shape[0], -1)
        )
    return logits


def joint_ce_step(
    model, diffusion, batch, target_items: Tensor, cached_ids: Tensor,
    timesteps: Tensor, seed: int, score: str = "dot",
):
    """Reference no-context step used by numerical regression tests."""
    generator = torch.Generator(device=timesteps.device).manual_seed(seed)
    pair = model.embed_history_target(batch)
    jitter = torch.randn(pair.target.shape, generator=generator, device=timesteps.device)
    noise = torch.randn(pair.target.shape, generator=generator, device=timesteps.device)
    std = diffusion._extract(
        diffusion.sqrt_one_minus_alphas_cumprod,
        torch.zeros(1, dtype=torch.long, device=timesteps.device),
        torch.Size([1, 1, 1]),
    )
    x_start = pair.target + std * jitter
    x_t = diffusion.q_sample(x_start, timesteps, noise=noise)
    representation = model(batch, x_t, diffusion._scale_timesteps(timesteps))
    logits = joint_item_logits(model, cached_ids, representation, score)
    nll = F.cross_entropy(logits, target_items, reduction="none")
    return {"loss": nll, "item_logits": logits, "x_t": x_t}


@torch.no_grad()
def sample_joint_ce(
    model, diffusion, batch, cached_ids: Tensor, num_steps: int = 20,
    initial_noise: Optional[Tensor] = None, score: str = "dot",
) -> dict[str, Tensor]:
    """Ordinary direct-z DDIM chain; final scores rank all legal items."""
    device = batch.sem_ids.device
    batch_size = batch.sem_ids.shape[0]
    dtype = model.position_embeddings.weight.dtype
    shape = (batch_size, model.sem_ids_dim, model.embedding_dim)
    if initial_noise is None:
        x = torch.randn(shape, device=device, dtype=dtype)
    else:
        if tuple(initial_noise.shape) != shape:
            raise ValueError(f"initial_noise must have shape {shape}")
        x = initial_noise.to(device=device, dtype=dtype).clone()
    gap = max(1, diffusion.num_timesteps // num_steps)
    indices = list(range(diffusion.num_timesteps))[::-1][::gap]
    if indices[-1] != 0:
        indices.append(0)
    final_logits = None
    for reverse_index, index in enumerate(indices):
        t = torch.full((batch_size,), index, dtype=torch.long, device=device)
        representation = model(batch, x, diffusion._scale_timesteps(t))
        logits = joint_item_logits(model, cached_ids, representation, score)
        next_t = None
        if reverse_index + 1 < len(indices):
            next_t = torch.full_like(t, indices[reverse_index + 1])
        x = diffusion.ddim_next(x, representation, t, next_t)
        final_logits = logits
    return {
        "x": x,
        "representation": representation,
        "item_logits": final_logits,
        "top_items": final_logits.topk(min(20, final_logits.shape[1]), dim=-1).indices,
    }
