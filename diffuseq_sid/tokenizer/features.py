"""Strict loading for item features aligned to zero-based raw item IDs."""

from pathlib import Path

import numpy as np
import torch


def load_item_features(path, input_dim=None):
    path = Path(path)
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif path.suffix == ".npz":
        archive = np.load(path, allow_pickle=False)
        if "features" not in archive:
            raise ValueError("NPZ feature file must contain a 'features' array")
        values = archive["features"]
    elif path.suffix == ".pt":
        values = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(values, dict):
            values = values.get("features", values.get("x"))
        if values is None:
            raise ValueError("PT feature file must contain a tensor or a 'features'/'x' tensor")
    else:
        raise ValueError("Features must be .npy, .npz with 'features', or .pt")
    if not isinstance(values, torch.Tensor):
        values = torch.from_numpy(np.asarray(values))
    values = values.detach().cpu().float().contiguous()
    if values.ndim != 2:
        raise ValueError(f"Expected [num_items, feature_dim], got {tuple(values.shape)}")
    if values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("Feature matrix is too small")
    if input_dim is not None and values.shape[1] != input_dim:
        raise ValueError(f"Expected feature dim {input_dim}, got {values.shape[1]}")
    if not torch.isfinite(values).all():
        raise ValueError("Item features contain NaN or Inf")
    return values
