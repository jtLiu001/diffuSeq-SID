"""Optional clean/re-noised true-SID conditions and legal adaptive beam search."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .joint_ce import joint_item_logits

CONTEXT_MODES = ("none", "clean", "renoise")


def sample_reveal_mask(
    batch_size: int, width: int, device: torch.device, seed: int,
    visible_count: Optional[int] = None,
) -> Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    if visible_count is None:
        counts = torch.randint(0, width, (batch_size,), generator=generator, device=device)
    else:
        if not 0 <= visible_count <= width:
            raise ValueError("visible_count must be in [0, SID width]")
        counts = torch.full((batch_size,), visible_count, dtype=torch.long, device=device)
    positions = torch.argsort(
        torch.rand((batch_size, width), generator=generator, device=device), dim=1
    )
    ranks = torch.empty_like(positions)
    ranks.scatter_(1, positions, torch.arange(width, device=device).expand(batch_size, -1))
    return ranks < counts[:, None]


def compatibility_mask(cached_ids: Tensor, revealed_codes: Tensor, reveal_mask: Tensor) -> Tensor:
    if cached_ids.ndim != 2 or revealed_codes.shape != reveal_mask.shape:
        raise ValueError("Invalid cached_ids, revealed_codes or reveal_mask shapes")
    if cached_ids.shape[1] != revealed_codes.shape[1]:
        raise ValueError("SID width mismatch")
    return (
        (cached_ids[None] == revealed_codes[:, None]) | ~reveal_mask[:, None]
    ).all(dim=-1)


def conditional_item_logits(
    model, cached_ids: Tensor, representations: Tensor,
    revealed_codes: Tensor, reveal_mask: Tensor, score: str = "dot",
):
    raw = joint_item_logits(model, cached_ids, representations, score)
    compatible = compatibility_mask(cached_ids, revealed_codes, reveal_mask)
    if not compatible.any(dim=1).all():
        raise RuntimeError("A revealed assignment has no compatible legal item")
    return raw.masked_fill(~compatible, -torch.inf), compatible


def _forward(model, batch, model_input, timesteps, reveal_mask):
    if model.reveal_condition:
        return model(batch, model_input, timesteps, reveal_mask=reveal_mask)
    if reveal_mask.any():
        raise ValueError("A non-empty revealed condition requires reveal_condition=True")
    return model(batch, model_input, timesteps)


def partial_context_step(
    model, diffusion, batch, target_items: Tensor, cached_ids: Tensor,
    timesteps: Tensor, seed: int, score: str = "dot", context_mode: str = "none",
    reveal_mask: Optional[Tensor] = None, x0_jitter: bool = False,
):
    """Single random-t forward with conditional legal-item CE as the only loss."""
    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"Unknown context mode: {context_mode}")
    clean_target = model.embed_history_target(batch).target
    batch_size, width, _ = clean_target.shape
    if reveal_mask is None:
        reveal_mask = sample_reveal_mask(
            batch_size, width, timesteps.device, seed + 17
        ) if context_mode != "none" else torch.zeros(
            batch_size, width, dtype=torch.bool, device=timesteps.device
        )
    if reveal_mask.shape != (batch_size, width) or reveal_mask.dtype != torch.bool:
        raise ValueError("reveal_mask must be boolean [batch, SID width]")
    if context_mode == "none" and reveal_mask.any():
        raise ValueError("context_mode=none requires an empty reveal mask")
    if context_mode != "none" and not model.reveal_condition:
        raise ValueError("Partial context models require reveal_condition=True")

    generator = torch.Generator(device=timesteps.device).manual_seed(seed)
    jitter = torch.randn(clean_target.shape, generator=generator, device=timesteps.device)
    noise = torch.randn(clean_target.shape, generator=generator, device=timesteps.device)
    std = diffusion._extract(
        diffusion.sqrt_one_minus_alphas_cumprod,
        torch.zeros(1, dtype=torch.long, device=timesteps.device),
        torch.Size([1, 1, 1]),
    )
    noisy_start = clean_target + std * jitter if x0_jitter else clean_target
    x_start = torch.where(reveal_mask[..., None], clean_target, noisy_start)
    x_t = diffusion.q_sample(x_start, timesteps, noise=noise)
    if context_mode == "clean":
        model_input = torch.where(reveal_mask[..., None], clean_target, x_t)
    else:
        model_input = x_t
    representation = _forward(
        model, batch, model_input, diffusion._scale_timesteps(timesteps), reveal_mask
    )
    logits, compatible = conditional_item_logits(
        model, cached_ids, representation, batch.sem_ids_fut, reveal_mask, score
    )
    nll = F.cross_entropy(logits, target_items, reduction="none")
    return {
        "loss": nll,
        "joint_nll": nll,
        "mse_not_optimized": (representation - x_start).square().mean(dim=(1, 2)),
        "clean_mse_not_optimized": (representation - clean_target).square().mean(dim=(1, 2)),
        "representation": representation,
        "item_logits": logits,
        "x_t": x_t,
        "model_input": model_input,
        "clean_target": clean_target,
        "reveal_mask": reveal_mask,
        "compatible": compatible,
    }


def _index_batch(batch, indices: Tensor):
    return batch.__class__(*[
        value.index_select(0, indices) if isinstance(value, Tensor) else value
        for value in batch
    ])


def _fixed_embeddings(model, fixed: Tensor, like: Tensor):
    clean = torch.zeros_like(like)
    for level, codebook in enumerate(model.sid_embedding.codebooks()):
        selected = fixed[:, level] >= 0
        if selected.any():
            clean[selected, level] = codebook[fixed[selected, level]].to(like.dtype)
    return clean


def level_log_scores(
    log_probability: Tensor, cached_ids: Tensor, active_codes: Tensor, level: int
) -> Tensor:
    """Memory-bounded per-code logsumexp over all compatible legal items."""
    if log_probability.shape[1] != cached_ids.shape[0]:
        raise ValueError("Item probability and cached SID sizes differ")
    code_indices = torch.searchsorted(active_codes, cached_ids[:, level])
    beam = log_probability.shape[0]
    indices = code_indices[None].expand(beam, -1)
    max_values = log_probability.new_full((beam, active_codes.shape[0]), -torch.inf)
    max_values.scatter_reduce_(1, indices, log_probability, reduce="amax", include_self=True)
    gathered_max = max_values.gather(1, indices)
    safe_delta = torch.where(
        torch.isneginf(log_probability), torch.zeros_like(log_probability),
        log_probability - gathered_max,
    )
    weights = safe_delta.exp().masked_fill(torch.isneginf(log_probability), 0.0)
    sums = log_probability.new_zeros((beam, active_codes.shape[0]))
    sums.scatter_add_(1, indices, weights)
    values = max_values + sums.log()
    return torch.where(sums > 0, values, torch.full_like(values, -torch.inf))


@torch.no_grad()
def sample_partial_context(
    model, diffusion, batch, cached_ids: Tensor, context_mode: str,
    num_steps: int = 20, beam_size: int = 20,
    initial_noise: Optional[Tensor] = None, score: str = "dot",
):
    """Adaptive legal beam with clean or re-noised fixed discrete conditions."""
    if context_mode not in ("clean", "renoise"):
        raise ValueError("Partial beam sampling requires clean or renoise")
    if not model.reveal_condition:
        raise ValueError("Partial beam sampling requires reveal_condition=True")
    device = batch.sem_ids.device
    users = batch.sem_ids.shape[0]
    width = model.sem_ids_dim
    dtype = model.position_embeddings.weight.dtype
    shape = (users, width, model.embedding_dim)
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
    if len(indices) < width:
        raise ValueError("Partial beam sampling needs at least SID-width states")
    fixation = [0] * len(indices)
    for point in np.linspace(0, len(indices) - 1, num=width, dtype=int).tolist():
        fixation[point] = 1

    fixed = torch.full((users, width), -1, dtype=torch.long, device=device)
    compatible = torch.ones(users, cached_ids.shape[0], dtype=torch.bool, device=device)
    scores = torch.zeros(users, device=device)
    user_indices = torch.arange(users, device=device)
    active_codes = [cached_ids[:, level].unique(sorted=True) for level in range(width)]

    for reverse_index, index in enumerate(indices):
        current_batch = _index_batch(batch, user_indices)
        t = torch.full((x.shape[0],), index, dtype=torch.long, device=device)
        reveal_mask = fixed >= 0
        if context_mode == "clean":
            clean = _fixed_embeddings(model, fixed, x)
            model_input = torch.where(reveal_mask[..., None], clean, x)
        else:
            model_input = x
        representation = _forward(
            model, current_batch, model_input, diffusion._scale_timesteps(t), reveal_mask
        )
        logits, _ = conditional_item_logits(
            model, cached_ids, representation, fixed.clamp_min(0), reveal_mask, score
        )
        pred_xstart = torch.where(
            reveal_mask[..., None], _fixed_embeddings(model, fixed, x), representation
        )
        parent_x = x
        parent_map = torch.arange(x.shape[0], device=device)

        if fixation[reverse_index]:
            log_probability = logits.log_softmax(dim=1)
            confidence = logits.new_full((x.shape[0], width), -torch.inf)
            level_values = []
            for level, codes in enumerate(active_codes):
                values = level_log_scores(log_probability, cached_ids, codes, level)
                level_values.append(values)
                free = fixed[:, level] < 0
                confidence[free, level] = values[free].max(dim=1).values
            selected_levels = confidence.argmax(dim=1)
            parent_parts, child_parts, score_parts = [], [], []
            for level, values in enumerate(level_values):
                rows = torch.nonzero(selected_levels == level, as_tuple=False).flatten()
                if rows.numel() == 0:
                    continue
                candidate_scores = scores[rows, None] + values[rows]
                k = min(beam_size, candidate_scores.shape[1])
                top_scores, top_ids = candidate_scores.topk(k, dim=1)
                valid = torch.isfinite(top_scores)
                parent_parts.append(rows[:, None].expand(-1, k)[valid])
                child_parts.append(active_codes[level][top_ids[valid]])
                score_parts.append(top_scores[valid])
            if not parent_parts:
                raise RuntimeError("No legal partial-context beam remains")
            parent_map = torch.cat(parent_parts)
            child_codes = torch.cat(child_parts)
            scores = torch.cat(score_parts)
            child_users = user_indices[parent_map]
            keep_parts = []
            for user in range(users):
                rows = torch.nonzero(child_users == user, as_tuple=False).flatten()
                if rows.numel() == 0:
                    raise RuntimeError(f"User {user} lost every partial-context beam")
                rows = rows[torch.argsort(scores[rows], descending=True)[:beam_size]]
                keep_parts.append(rows)
            keep = torch.cat(keep_parts)
            parent_map = parent_map[keep]
            child_codes = child_codes[keep]
            scores = scores[keep]
            selected = selected_levels[parent_map]
            fixed = fixed[parent_map].clone()
            fixed[torch.arange(fixed.shape[0], device=device), selected] = child_codes
            compatible = compatible[parent_map] & (
                cached_ids[:, selected].transpose(0, 1) == child_codes[:, None]
            )
            user_indices = user_indices[parent_map]
            pred_xstart = pred_xstart[parent_map]
            pred_xstart = torch.where(
                (fixed >= 0)[..., None], _fixed_embeddings(model, fixed, pred_xstart), pred_xstart
            )
            parent_x = parent_x[parent_map]
            t = t[parent_map]

        next_t = None
        if reverse_index + 1 < len(indices):
            next_t = torch.full_like(t, indices[reverse_index + 1])
        x = diffusion.ddim_next(parent_x, pred_xstart, t, next_t)

    if (fixed < 0).any() or not (compatible.sum(dim=1) == 1).all():
        raise RuntimeError("Partial beam did not end with one legal item per beam")
    final_items = compatible.long().argmax(dim=1)
    limit = min(beam_size, cached_ids.shape[0])
    top_items = final_items.new_full((users, limit), -1)
    top_scores = scores.new_full((users, limit), -torch.inf)
    top_codes = fixed.new_full((users, limit, width), -1)
    for user in range(users):
        rows = torch.nonzero(user_indices == user, as_tuple=False).flatten()
        rows = rows[torch.argsort(scores[rows], descending=True)]
        seen = set()
        output_index = 0
        for row in rows.tolist():
            item = int(final_items[row])
            if item in seen:
                continue
            seen.add(item)
            top_items[user, output_index] = item
            top_scores[user, output_index] = scores[row]
            top_codes[user, output_index] = fixed[row]
            output_index += 1
            if output_index == limit:
                break
    return {
        "top_items": top_items,
        "top_scores": top_scores,
        "top_codes": top_codes,
        "x": x,
        "fixed": fixed,
        "user_indices": user_indices,
    }
