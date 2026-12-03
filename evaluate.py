"""Read-only normal/shuffled evaluation of plain and partial-context beam chains."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from diffuseq_sid.data import BeautyTestData, FrozenSidTokenizer, SeqBatch, batch_to, load_beauty_data
from diffuseq_sid.joint_ce import sample_joint_ce
from diffuseq_sid.partial_context import sample_partial_context
from diffuseq_sid.runtime import (
    build_model_and_diffusion, resolve_path, sha256,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--users", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--nfe", type=int, default=20)
    parser.add_argument("--beam-size", type=int, default=20)
    parser.add_argument("--score", choices=["dot", "distance"])
    parser.add_argument("--modes", choices=["clean", "renoise"], nargs="+", default=["clean"])
    parser.add_argument("--no-beam", action="store_true")
    parser.add_argument("--seed", type=int, default=99102)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def merge_ranking(sums, top, target):
    count = target.shape[0]
    for k in (1, 4, 10, 20):
        cutoff = min(k, top.shape[1])
        hit = (((top[:, :cutoff] == target[:, None]) & (top[:, :cutoff] >= 0)).any(dim=1)).float()
        sums[f"recall{k}"] = sums.get(f"recall{k}", 0.0) + float(hit.sum())
    valid = top >= 0
    hits = (top == target[:, None]) & valid
    ranks = hits.float().argmax(dim=1)
    ndcg = torch.where(
        hits.any(dim=1), 1.0 / torch.log2(ranks.float() + 2.0), torch.zeros_like(ranks.float())
    )
    sums["ndcg20"] = sums.get("ndcg20", 0.0) + float(ndcg.sum())
    sums["top1_values"] = sums.get("top1_values", set()) | set(top[:, 0].tolist())
    sums["top20_values"] = sums.get("top20_values", set()) | set(top[valid].tolist())
    sums["empty_slots"] = sums.get("empty_slots", 0.0) + float((top < 0).float().sum())
    sums["slots"] = sums.get("slots", 0) + top.numel()
    sums["users"] = sums.get("users", 0) + count


def finalize(sums):
    users = sums["users"]
    result = {
        key: value / users for key, value in sums.items()
        if key.startswith("recall") or key in {"ndcg20", "joint_nll"}
    }
    result["top1_unique_items"] = len(sums["top1_values"])
    result["top20_union_items"] = len(sums["top20_values"])
    result["empty_slots"] = sums["empty_slots"] / sums["slots"]
    result["users"] = users
    return result


@torch.no_grad()
def main():
    args = parse_args()
    if not args.no_beam and args.beam_size < 20:
        raise ValueError("Beauty top-20 comparison requires beam-size >= 20")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = resolve_path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    data_path = resolve_path(args.data or config["data"])
    data = load_beauty_data(data_path)
    cached_ids = checkpoint["cached_ids"].to(device).long()
    tokenizer = FrozenSidTokenizer(cached_ids)
    model, diffusion = build_model_and_diffusion(
        config["model"], config["diffusion"], data["n_items"]
    )
    if not model.reveal_condition and not args.no_beam:
        raise ValueError("Beam evaluation requires a reveal-enabled checkpoint")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    loader = DataLoader(BeautyTestData(data["test"]), batch_size=args.batch_size, shuffle=False)
    score = args.score or checkpoint.get("joint_score", config["training"]["score"])
    modes = [] if args.no_beam else args.modes
    methods = ["plain"] + [f"{mode}_beam" for mode in modes]
    metrics = {
        (method, condition): {} for method in methods for condition in ("normal", "shuffled")
    }
    elapsed = {(method, condition): 0.0 for method in methods for condition in ("normal", "shuffled")}
    overlap_sums = {method: 0.0 for method in methods}
    overlap_users = 0
    batches = 0
    started_all = time.perf_counter()
    for index, raw in enumerate(loader):
        if index * args.batch_size >= args.users:
            break
        remaining = args.users - index * args.batch_size
        if raw.ids.shape[0] > remaining:
            raw = SeqBatch(*(value[:remaining] for value in raw))
        raw = batch_to(raw, device)
        target = raw.ids_fut[:, 0]
        normal = tokenizer(raw)
        generator = torch.Generator(device=device).manual_seed(args.seed + index)
        permutation = torch.randperm(target.shape[0], generator=generator, device=device)
        changed = normal._replace(
            sem_ids=normal.sem_ids[permutation], seq_mask=normal.seq_mask[permutation],
            token_type_ids=normal.token_type_ids[permutation],
        )
        initial = torch.randn(
            target.shape[0], model.sem_ids_dim, model.embedding_dim,
            generator=generator, device=device,
        )
        predictions = {}
        for condition, current in (("normal", normal), ("shuffled", changed)):
            started = time.perf_counter()
            plain = sample_joint_ce(
                model, diffusion, current, cached_ids,
                num_steps=args.nfe, initial_noise=initial, score=score,
            )
            elapsed[("plain", condition)] += time.perf_counter() - started
            predictions[("plain", condition)] = plain["top_items"]
            merge_ranking(metrics[("plain", condition)], plain["top_items"], target)
            nll = F.cross_entropy(plain["item_logits"], target, reduction="none")
            key = metrics[("plain", condition)]
            key["joint_nll"] = key.get("joint_nll", 0.0) + float(nll.sum())
            for mode in modes:
                method = f"{mode}_beam"
                started = time.perf_counter()
                beam = sample_partial_context(
                    model, diffusion, current, cached_ids, mode,
                    num_steps=args.nfe, beam_size=args.beam_size,
                    initial_noise=initial, score=score,
                )
                elapsed[(method, condition)] += time.perf_counter() - started
                predictions[(method, condition)] = beam["top_items"]
                merge_ranking(metrics[(method, condition)], beam["top_items"], target)
        for method in methods:
            left = predictions[(method, "normal")]
            right = predictions[(method, "shuffled")]
            overlap = (
                ((left[:, :, None] == right[:, None, :]) & (left[:, :, None] >= 0) & (right[:, None, :] >= 0))
                .any(dim=-1).float().mean(dim=1)
            )
            overlap_sums[method] += float(overlap.sum())
        overlap_users += target.shape[0]
        batches += 1
        print(json.dumps({"completed_batches": batches, "users": overlap_users}), flush=True)
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(checkpoint_path),
        "training_context_mode": checkpoint.get("context_mode", "none"),
        "training_step": checkpoint.get("iter", checkpoint.get("step")),
        "config": vars(args),
        "score": score,
        "elapsed_seconds_total": time.perf_counter() - started_all,
        "metrics": {},
    }
    for method in methods:
        for condition in ("normal", "shuffled"):
            result["metrics"][f"{method}_{condition}"] = finalize(metrics[(method, condition)])
            result["metrics"][f"{method}_{condition}"]["elapsed_seconds"] = elapsed[(method, condition)]
        result["metrics"][f"{method}_normal_shuffled_top20_overlap"] = (
            overlap_sums[method] / overlap_users
        )
    output = resolve_path(args.output) if args.output else checkpoint_path.parent / "evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str), flush=True)
    print("STANDALONE_BEAUTY_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
