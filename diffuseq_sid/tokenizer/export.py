"""Corpus SID export, including the original collision-suffix rule."""

import torch


def _get_hits(query, key):
    return (key.unsqueeze(0) == query.unsqueeze(1)).all(dim=-1)


@torch.no_grad()
def precompute_corpus_ids(model, features, batch_size=512):
    """Encode items in row order and append each semantic tuple's collision rank."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    cached_semantic = None
    collision_parts = []
    for batch in features.split(batch_size, dim=0):
        batch = batch.to(device)
        batch_ids = model.get_semantic_ids(batch, gumbel_t=0.001).sem_ids
        hits = torch.tril(_get_hits(batch_ids, batch_ids), diagonal=-1).sum(dim=-1)
        if cached_semantic is None:
            cached_semantic = batch_ids.clone()
        else:
            hits = hits + _get_hits(batch_ids, cached_semantic).sum(dim=-1)
            cached_semantic = torch.cat([cached_semantic, batch_ids], dim=0)
        collision_parts.append(hits)
    collision = torch.cat(collision_parts, dim=0).long()
    result = torch.cat([cached_semantic.long(), collision.unsqueeze(1)], dim=1).cpu()
    if was_training:
        model.train()
    return result


def sid_statistics(cached_ids):
    semantic = cached_ids[:, :-1]
    return {
        "n_items": int(cached_ids.shape[0]),
        "sid_shape": list(cached_ids.shape),
        "semantic_used_codes": [int(semantic[:, level].unique().numel()) for level in range(semantic.shape[1])],
        "unique_semantic_tuples": int(semantic.unique(dim=0).shape[0]),
        "collision_suffix_rate": float((cached_ids[:, -1] > 0).float().mean()),
    }
