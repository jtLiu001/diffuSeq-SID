"""Fast synthetic smoke for the actual RQ training and SID export CLIs."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffuseq_sid.runtime import load_frozen_asset
from diffuseq_sid.tokenizer import build_rqvae


def run(command):
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Smoke command timed out: {command}\n{error.stdout}\n{error.stderr}") from error
    if result.returncode:
        raise RuntimeError(result.stdout + "\n" + result.stderr)
    return result.stdout


def main():
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        work = Path(directory)
        rng = np.random.default_rng(7)
        features = rng.normal(size=(48, 12)).astype(np.float32)
        feature_path = work / "features.npy"
        np.save(feature_path, features, allow_pickle=False)
        model_config = {
            "input_dim": 12, "embed_dim": 8, "hidden_dims": [16],
            "codebook_size": 4, "codebook_kmeans_init": True,
            "codebook_normalize": False, "codebook_sim_vq": False,
            "codebook_mode": "ROTATION_TRICK", "n_layers": 3,
            "commitment_weight": 0.25, "n_cat_features": 0,
        }
        rq_config = {
            "name": "synthetic RQ smoke", "features": str(feature_path),
            "model": model_config,
            "training": {
                "iterations": 2, "batch_size": 8, "learning_rate": 0.0005,
                "weight_decay": 0.01, "gumbel_temperature": 0.2,
                "kmeans_init_items": 48, "save_every": 2, "workers": 0, "seed": 102,
            },
        }
        rq_config_path = work / "rq.json"
        rq_config_path.write_text(json.dumps(rq_config), encoding="utf-8")
        generator_config = {
            "model": {
                "codebook_size": 4, "n_layers": 3, "embedding_dim": 16,
                "max_history_length": 4, "hidden_t_dim": 16, "hidden_size": 32,
                "num_hidden_layers": 2, "num_attention_heads": 4,
                "intermediate_size": 64, "dropout": 0.0, "reveal_condition": True,
            }
        }
        generator_path = work / "generator.json"
        generator_path.write_text(json.dumps(generator_config), encoding="utf-8")
        output = work / "rq_run"
        base = [sys.executable, str(ROOT / "train_rqvae.py"), "--config", str(rq_config_path),
                "--features", str(feature_path), "--output-dir", str(output), "--workers", "0"]
        print("SMOKE_STAGE train_rqvae", flush=True)
        run(base)
        checkpoint = output / "checkpoint_final.pt"
        print("SMOKE_STAGE resume", flush=True)
        run(base + ["--resume", str(checkpoint), "--steps", "3", "--save-every", "3"])
        asset = work / "sid_asset"
        print("SMOKE_STAGE export_sid", flush=True)
        run([
            sys.executable, str(ROOT / "export_sid.py"), "--checkpoint", str(checkpoint),
            "--features", str(feature_path), "--output-dir", str(asset),
            "--generator-config", str(generator_path),
        ])
        tokenizer, _, manifest = load_frozen_asset(asset, torch.device("cpu"))
        assert tokenizer.cached_ids.shape == (48, 4)
        assert len({tuple(row) for row in tokenizer.cached_ids.tolist()}) == 48
        assert manifest["source_rq_checkpoint_iter"] == 2
        restored = build_rqvae({**model_config, "codebook_kmeans_init": False})
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        restored.load_state_dict(state["model"], strict=True)
        assert np.isfinite(state["latest_metrics"]["loss"])
        print(json.dumps({
            "status": "TOKENIZER_PIPELINE_SMOKE_PASSED", "steps": 3,
            "items": 48, "sid_shape": [48, 4],
            "final_loss": state["latest_metrics"]["loss"],
        }), flush=True)


if __name__ == "__main__":
    main()
