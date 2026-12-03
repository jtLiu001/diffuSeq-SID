"""Train the minimal Beauty DiffuSeq-SID model with optional partial SID context."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

from diffuseq_sid.data import (
    BeautyTestData, FullPrefixSeqData, RandomSubsampleSeqData, batch_to, load_beauty_data,
)
from diffuseq_sid.joint_ce import sample_joint_ce
from diffuseq_sid.partial_context import partial_context_step, sample_reveal_mask
from diffuseq_sid.runtime import (
    ROOT, build_model_and_diffusion, load_frozen_asset, load_json, package_code_hashes,
    resolve_path, restore_rng, rng_state, sha256,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/beauty_clean_fullprefix_1k.json"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--asset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/beauty_clean_fullprefix_1k"))
    parser.add_argument("--context-mode", choices=["none", "clean", "renoise"])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--scheduler-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-size", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--score", choices=["dot", "distance"])
    parser.add_argument("--nfe", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-initial-eval", action="store_true")
    return parser.parse_args()


def ndcg20(top, target):
    hits = top == target[:, None]
    ranks = hits.float().argmax(dim=1)
    return torch.where(
        hits.any(dim=1), 1.0 / torch.log2(ranks.float() + 2.0), torch.zeros_like(ranks.float())
    )


def main():
    args = parse_args()
    config_path = resolve_path(args.config)
    config = load_json(config_path)
    training = dict(config["training"])
    for key in (
        "context_mode", "steps", "scheduler_steps", "batch_size", "eval_size",
        "eval_every", "workers", "learning_rate", "score", "nfe", "seed",
    ):
        value = getattr(args, key)
        if value is not None:
            training[key] = value
    if training["scheduler_steps"] is None:
        training["scheduler_steps"] = training["steps"]
    if training["steps"] < 1 or training["eval_every"] < 1:
        raise ValueError("steps and eval_every must be positive")
    if training["scheduler_steps"] < training["steps"]:
        raise ValueError("scheduler_steps must be >= steps")
    data_path = resolve_path(args.data or config["data"])
    asset_dir = resolve_path(args.asset_dir or config["asset_dir"])
    output_dir = resolve_path(args.output_dir)

    torch.manual_seed(training["seed"])
    np.random.seed(training["seed"])
    random.seed(training["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_beauty_data(data_path)
    tokenizer, asset_model_config, asset_manifest = load_frozen_asset(asset_dir, device)
    if asset_model_config != config["model"]:
        raise ValueError("Config model architecture differs from the frozen asset")
    if data["n_items"] != tokenizer.cached_ids.shape[0]:
        raise ValueError("Beauty and frozen SID item counts differ")
    fit_sequences = FullPrefixSeqData(data["train"], data["max_seq_len"])
    audit_sequences = RandomSubsampleSeqData(data["train"], data["max_seq_len"])
    test_sequences = BeautyTestData(data["test"])
    model, diffusion = build_model_and_diffusion(
        config["model"], config["diffusion"], data["n_items"]
    )
    model.to(device)
    optimizer = AdamW(
        model.parameters(), lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1.0 - step / training["scheduler_steps"])
    )
    train_loader = DataLoader(
        fit_sequences, batch_size=training["batch_size"], shuffle=True,
        num_workers=training["workers"], persistent_workers=training["workers"] > 0,
    )
    eval_loaders = {
        "train_subsample": DataLoader(
            audit_sequences, batch_size=training["eval_size"], shuffle=False, num_workers=0
        ),
        "test": DataLoader(
            test_sequences, batch_size=training["eval_size"], shuffle=False, num_workers=0
        ),
    }
    cached_ids = tokenizer.cached_ids.long()
    code_hashes = package_code_hashes()
    run_config = {
        "name": config["name"], "data": str(args.data or config["data"]),
        "asset_dir": str(args.asset_dir or config["asset_dir"]),
        "model": config["model"], "diffusion": config["diffusion"], "training": training,
    }
    provenance = {
        "design_ids": [
            "PARTIAL-DISCRETE-CONTEXT", "STATE-CLEAN-VS-RENOISE",
            "CONDITIONAL-LEGAL-CE", "DATA-FULL-PREFIX",
        ],
        "objective": "joint CE over legal items compatible with revealed ground-truth SID positions",
        "item_score": "additive across SID positions; not a full-rank item head",
        "x0_jitter_unrevealed": True,
        "training_examples": len(fit_sequences),
        "validation_target_appended_before_window_sampling": False,
        "data_sha256": sha256(data_path),
        "data_raw_sha256": data["raw_sha256"],
        "frozen_asset": asset_manifest,
        "code_sha256": code_hashes,
        "initialization_note": "No unused RQ network is constructed before model initialization",
        "python": __import__("sys").version,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": str(device),
    }
    start_step = 0
    history = []
    initial = None
    if args.resume:
        resumed = torch.load(resolve_path(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        start_step = resumed["iter"] + 1
        restore_rng(resumed["rng"])
        history_path = output_dir / "history.json"
        if history_path.exists():
            saved = json.loads(history_path.read_text(encoding="utf-8"))
            history = saved["history"]
            initial = saved.get("initial")
        print(f"resumed={args.resume} step={start_step}", flush=True)

    def shuffled_history(batch, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        permutation = torch.randperm(batch.sem_ids.shape[0], generator=generator, device=device)
        return batch._replace(
            sem_ids=batch.sem_ids[permutation], seq_mask=batch.seq_mask[permutation],
            token_type_ids=batch.token_type_ids[permutation],
        )

    def overlap(left, right):
        return (left[:, :, None] == right[:, None, :]).any(dim=-1).float().mean(dim=1)

    @torch.no_grad()
    def evaluate(split, seed, full_chain):
        model.eval()
        sums = {}
        count = 0

        def add(name, values):
            sums[name] = sums.get(name, 0.0) + float(values.float().sum())

        def add_ranking(prefix, top, target):
            add(prefix + "recall1", (top[:, 0] == target).float())
            add(prefix + "recall20", (top == target[:, None]).any(dim=1).float())
            add(prefix + "ndcg20", ndcg20(top, target))

        for index, raw in enumerate(eval_loaders[split]):
            if index >= 1:
                break
            random.seed(seed + index)
            raw = batch_to(raw, device)
            target_items = raw.ids_fut[:, 0]
            batch = tokenizer(raw)
            changed = shuffled_history(batch, seed + 1000 + index)
            terminal = torch.full(
                (target_items.shape[0],), diffusion.num_timesteps - 1,
                dtype=torch.long, device=device,
            )
            visible_levels = (0,) if training["context_mode"] == "none" else (0, 2)
            for visible in visible_levels:
                mask = sample_reveal_mask(
                    target_items.shape[0], model.sem_ids_dim, device,
                    seed + 2000 + visible, visible_count=visible,
                )
                outputs = [
                    partial_context_step(
                        model, diffusion, current, target_items, cached_ids, terminal,
                        seed + 3000 + visible, training["score"], training["context_mode"],
                        mask, True,
                    )
                    for current in (batch, changed)
                ]
                for condition, output in zip(("normal", "shuffled"), outputs):
                    prefix = f"v{visible}_{condition}_"
                    add(prefix + "joint_nll", output["joint_nll"])
                    add_ranking(prefix, output["item_logits"].topk(20, dim=1).indices, target_items)
                add(f"v{visible}_top20_overlap", overlap(
                    outputs[0]["item_logits"].topk(20, dim=1).indices,
                    outputs[1]["item_logits"].topk(20, dim=1).indices,
                ))
                relative = (
                    (outputs[0]["representation"] - outputs[1]["representation"]).norm(dim=(1, 2))
                    / outputs[0]["representation"].norm(dim=(1, 2)).clamp_min(1e-12)
                )
                add(f"v{visible}_relative_output_change", relative)

            if full_chain:
                generator = torch.Generator(device=device).manual_seed(seed + 4000 + index)
                initial_noise = torch.randn(
                    target_items.shape[0], model.sem_ids_dim, model.embedding_dim,
                    generator=generator, device=device,
                )
                results = [
                    sample_joint_ce(
                        model, diffusion, current, cached_ids,
                        num_steps=training["nfe"], initial_noise=initial_noise,
                        score=training["score"],
                    )
                    for current in (batch, changed)
                ]
                for condition, result in zip(("normal", "shuffled"), results):
                    prefix = f"plain_chain_{condition}_"
                    nll = F.cross_entropy(result["item_logits"], target_items, reduction="none")
                    add(prefix + "joint_nll", nll)
                    add_ranking(prefix, result["top_items"], target_items)
                    log_probability = result["item_logits"].log_softmax(dim=1)
                    probability = log_probability.exp()
                    add(prefix + "entropy", -(probability * log_probability).sum(dim=1))
                add("plain_chain_top20_overlap", overlap(results[0]["top_items"], results[1]["top_items"]))
            count += target_items.shape[0]
        result = {name: value / count for name, value in sums.items()}
        result["users"] = count
        model.train()
        return result

    def save_checkpoint(step, record):
        checkpoint = {
            "iter": step - 1, "variant": "diffuseq_sid",
            "config": run_config, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "cached_ids": cached_ids.cpu(), "context_mode": training["context_mode"],
            "joint_score": training["score"],
            "training_protocol": "random_t_conditional_legal_item_ce",
            "provenance": provenance, "code_sha256": code_hashes,
            "rng": rng_state(), "latest_metrics": record,
        }
        torch.save(checkpoint, output_dir / f"checkpoint_{step:06d}.pt")
        torch.save(checkpoint, output_dir / "checkpoint_final.pt")

    def write_history():
        (output_dir / "history.json").write_text(json.dumps({
            "config": run_config, "provenance": provenance,
            "initial": initial, "history": history,
        }, indent=2, default=str), encoding="utf-8")

    output_dir.mkdir(parents=True, exist_ok=True)
    if start_step == 0 and not args.skip_initial_eval:
        initial = {split: evaluate(split, training["seed"] + 100000, split == "test") for split in eval_loaders}
        save_checkpoint(0, {"initial": initial})
        write_history()
    started = time.time()
    global_step = start_step
    while global_step < training["steps"]:
        for raw in train_loader:
            if global_step >= training["steps"]:
                break
            random.seed(training["seed"] * 1000000 + global_step)
            raw = batch_to(raw, device)
            target_items = raw.ids_fut[:, 0]
            batch = tokenizer(raw)
            optimizer.zero_grad(set_to_none=True)
            generator = torch.Generator(device=device).manual_seed(
                training["seed"] * 3000000 + global_step
            )
            timesteps = torch.randint(
                0, diffusion.num_timesteps, (target_items.shape[0],),
                generator=generator, device=device,
            )
            output = partial_context_step(
                model, diffusion, batch, target_items, cached_ids, timesteps,
                training["seed"] * 2000000 + global_step, training["score"],
                training["context_mode"], reveal_mask=None, x0_jitter=True,
            )
            loss = output["loss"].mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite conditional CE at step {global_step}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step % training["eval_every"] == 0 or global_step == training["steps"]:
                record = {
                    "step": global_step, "loss": loss.item(),
                    "train_joint_nll": output["joint_nll"].mean().item(),
                    "seconds_per_step": (time.time() - started) / max(1, global_step - start_step),
                }
                for split in eval_loaders:
                    record[split] = evaluate(
                        split, training["seed"] + 100000 + global_step, split == "test"
                    )
                history.append(record)
                save_checkpoint(global_step, record)
                write_history()
                print(json.dumps({
                    "step": global_step, "loss": record["loss"],
                    "seconds_per_step": record["seconds_per_step"],
                    "train_v0_nll": record["train_subsample"]["v0_normal_joint_nll"],
                    "test_v0_nll": record["test"]["v0_normal_joint_nll"],
                    "test_v0_shuffled_nll": record["test"]["v0_shuffled_joint_nll"],
                    "test_v0_recall20": record["test"]["v0_normal_recall20"],
                    "test_v2_nll": record["test"].get("v2_normal_joint_nll"),
                    "test_v2_shuffled_nll": record["test"].get("v2_shuffled_joint_nll"),
                    "plain_chain_nll": record["test"]["plain_chain_normal_joint_nll"],
                    "plain_chain_recall20": record["test"]["plain_chain_normal_recall20"],
                    "plain_chain_ndcg20": record["test"]["plain_chain_normal_ndcg20"],
                }), flush=True)
    print("STANDALONE_BEAUTY_RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
