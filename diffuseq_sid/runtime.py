"""Configuration, provenance and checkpoint helpers."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from .data import FrozenSidTokenizer
from .model import DiffusionSidModel, GaussianSidDiffusion

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_frozen_asset(asset_dir, device):
    asset_dir = resolve_path(asset_dir)
    manifest = load_json(asset_dir / "asset.json")
    model_config = load_json(asset_dir / "model_config.json")
    cached_ids = torch.from_numpy(np.load(asset_dir / "cached_ids.npy", allow_pickle=False)).long()
    cached_ids = cached_ids.to(device)
    if cached_ids.ndim != 2 or cached_ids.shape[1] != model_config["n_layers"] + 1:
        raise ValueError("Frozen SID asset shape does not match model config")
    if cached_ids.shape[0] != manifest["n_items"]:
        raise ValueError("Frozen SID asset item count mismatch")
    if len({tuple(row) for row in cached_ids.cpu().tolist()}) != cached_ids.shape[0]:
        raise ValueError("Complete SID tuples must uniquely identify every item")
    return FrozenSidTokenizer(cached_ids), model_config, manifest


def build_model_and_diffusion(model_config, diffusion_config, n_items: int):
    model = DiffusionSidModel(n_items=n_items, **model_config)
    diffusion = GaussianSidDiffusion(**diffusion_config)
    return model, diffusion


def package_code_hashes():
    paths = [ROOT / "train.py", ROOT / "evaluate.py", ROOT / "train_rqvae.py", ROOT / "export_sid.py"]
    paths += sorted((ROOT / "diffuseq_sid").rglob("*.py"))
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
