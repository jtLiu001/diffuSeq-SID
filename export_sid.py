"""Load a trained RQ-VAE and export a generator-compatible frozen SID asset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from diffuseq_sid.runtime import resolve_path, sha256
from diffuseq_sid.tokenizer import build_rqvae
from diffuseq_sid.tokenizer.export import precompute_corpus_ids, sid_statistics
from diffuseq_sid.tokenizer.features import load_item_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generator-config", type=Path, default=Path("configs/beauty_clean_fullprefix_1k.json"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    checkpoint_path = resolve_path(args.checkpoint)
    feature_path = resolve_path(args.features)
    output_dir = resolve_path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError("Output directory is non-empty; choose a new directory or pass --overwrite")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config = dict(checkpoint["model_config"])
    model_config["codebook_kmeans_init"] = False
    model = build_rqvae(model_config)
    model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model.to(device)
    features = load_item_features(feature_path, model_config["input_dim"])
    cached_ids = precompute_corpus_ids(model, features, args.batch_size)
    if len({tuple(row) for row in cached_ids.tolist()}) != cached_ids.shape[0]:
        raise RuntimeError("Collision suffixes failed to make complete SID tuples unique")

    generator_config = json.loads(resolve_path(args.generator_config).read_text(encoding="utf-8"))
    generator_model = generator_config["model"]
    if generator_model["codebook_size"] != model_config["codebook_size"] or generator_model["n_layers"] != model_config["n_layers"]:
        raise ValueError("Generator codebook size/layers differ from the RQ-VAE checkpoint")
    if int(cached_ids[:, :-1].max()) >= generator_model["codebook_size"]:
        raise ValueError("Exported semantic code exceeds generator vocabulary")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "cached_ids.npy", cached_ids.numpy(), allow_pickle=False)
    (output_dir / "model_config.json").write_text(json.dumps(generator_model, indent=2), encoding="utf-8")
    manifest = {
        "format_version": 2,
        "dataset": "Amazon Beauty P5",
        "id_convention": "row index is zero-based raw item ID; semantic levels plus collision suffix",
        "source_rq_checkpoint": checkpoint_path.name,
        "source_rq_checkpoint_sha256": sha256(checkpoint_path),
        "source_rq_checkpoint_iter": int(checkpoint["iter"]),
        "source_features": feature_path.name,
        "source_features_sha256": sha256(feature_path),
        "rq_model_config": checkpoint["model_config"],
        **sid_statistics(cached_ids),
        "cached_ids_sha256": hashlib.sha256(cached_ids.numpy().tobytes()).hexdigest(),
    }
    (output_dir / "asset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    print(f"SID_EXPORT_COMPLETE asset_dir={output_dir}", flush=True)


if __name__ == "__main__":
    main()
