"""Train the original RQ-VAE recipe without gin, wandb or accelerate."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

from diffuseq_sid.runtime import resolve_path, restore_rng, rng_state
from diffuseq_sid.tokenizer import build_rqvae
from diffuseq_sid.tokenizer.features import load_item_features


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/beauty_rqvae_50k.json"))
    parser.add_argument("--features", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/rqvae_beauty_50k"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = resolve_path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    training = dict(config["training"])
    for key in ("steps", "batch_size", "learning_rate", "save_every", "workers", "seed"):
        value = getattr(args, key)
        if value is not None:
            training["iterations" if key == "steps" else key] = value
    if training["iterations"] < 1 or training["batch_size"] < 1 or training["save_every"] < 1:
        raise ValueError("steps, batch_size and save_every must be positive")
    feature_path = resolve_path(args.features or config["features"])
    output_dir = resolve_path(args.output_dir)
    features = load_item_features(feature_path, config["model"]["input_dim"])
    if features.shape[0] < config["model"]["codebook_size"]:
        raise ValueError("k-means initialization requires at least codebook_size items")

    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training["seed"])
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model_config = dict(config["model"])
    if args.resume:
        model_config["codebook_kmeans_init"] = False
    model = build_rqvae(model_config).to(device)
    optimizer = AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    loader = DataLoader(
        TensorDataset(features), batch_size=training["batch_size"], shuffle=True,
        drop_last=False, num_workers=training["workers"],
        persistent_workers=training["workers"] > 0,
    )
    start_step = 0
    history = []
    if args.resume:
        checkpoint = torch.load(resolve_path(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["iter"]) + 1
        restore_rng(checkpoint["rng"])
        print(f"resumed={args.resume} step={start_step}", flush=True)
    if start_step >= training["iterations"]:
        raise ValueError("Resume checkpoint has already reached the requested steps")

    if start_step == 0 and model_config["codebook_kmeans_init"]:
        init_count = min(training["kmeans_init_items"], features.shape[0])
        with torch.no_grad():
            model(SimpleNamespace(x=features[:init_count].to(device)), training["gumbel_temperature"])

    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "name": config["name"], "features": str(args.features or config["features"]),
        "model": config["model"], "training": training,
    }

    def save(step, record):
        checkpoint = {
            "iter": step - 1, "variant": "rqvae", "config": run_config,
            "model_config": config["model"], "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "rng": rng_state(),
            "latest_metrics": record,
        }
        torch.save(checkpoint, output_dir / f"checkpoint_{step:06d}.pt")
        torch.save(checkpoint, output_dir / "checkpoint_final.pt")
        history.append(record)
        (output_dir / "history.json").write_text(json.dumps({
            "config": run_config, "history": history,
        }, indent=2), encoding="utf-8")

    model.train()
    global_step = start_step
    temperature = training["gumbel_temperature"]
    while global_step < training["iterations"]:
        for (batch,) in loader:
            if global_step >= training["iterations"]:
                break
            batch = SimpleNamespace(x=batch.to(device))
            optimizer.zero_grad(set_to_none=True)
            output = model(batch, gumbel_t=temperature)
            loss = output.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite RQ-VAE loss at step {global_step}")
            loss.backward()
            optimizer.step()
            global_step += 1
            if global_step % 100 == 0 or global_step == training["iterations"]:
                print(json.dumps({
                    "step": global_step, "loss": loss.item(),
                    "reconstruction_loss": output.reconstruction_loss.item(),
                    "rqvae_loss": output.rqvae_loss.item(),
                }), flush=True)
            if global_step % training["save_every"] == 0 or global_step == training["iterations"]:
                save(global_step, {
                    "step": global_step, "loss": loss.item(),
                    "reconstruction_loss": output.reconstruction_loss.item(),
                    "rqvae_loss": output.rqvae_loss.item(),
                })
    print(f"RQVAE_TRAINING_COMPLETE steps={global_step} checkpoint={output_dir / 'checkpoint_final.pt'}", flush=True)


if __name__ == "__main__":
    main()
