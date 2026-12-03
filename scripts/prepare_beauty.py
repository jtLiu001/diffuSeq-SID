"""Prepare compact Beauty sequences from the original P5 Beauty files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/beauty_sequences.pt"))
    parser.add_argument("--max-seq-len", type=int, default=20)
    args = parser.parse_args()
    sequential_path = args.raw_dir / "sequential_data.txt"
    datamaps_path = args.raw_dir / "datamaps.json"
    datamaps = json.loads(datamaps_path.read_text(encoding="utf-8"))
    n_items = len(datamaps["item2id"])
    mapped_ids = {int(value) - 1 for value in datamaps["item2id"].values()}
    if mapped_ids != set(range(n_items)):
        raise ValueError("datamaps item2id is not a contiguous one-based mapping")

    train, test_users, test_histories, test_targets = [], [], [], []
    with sequential_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            values = [int(value) for value in line.split()]
            if len(values) < 4:
                raise ValueError(f"Line {line_number} has fewer than three interactions")
            user = values[0]
            items = [item - 1 for item in values[1:]]
            if min(items) < 0 or max(items) >= n_items:
                raise ValueError(f"Line {line_number} contains an out-of-range item")
            train_items = items[:-2]
            train.append({
                "user_id": user,
                "items": train_items,
                "validation_target": items[-2],
            })
            history = items[-(args.max_seq_len + 1):-1]
            history += [-1] * (args.max_seq_len - len(history))
            test_users.append(user)
            test_histories.append(history)
            test_targets.append(items[-1])

    prefix_rows = sum(
        max(0, min(args.max_seq_len, len(row["items"])) - 1) for row in train
    )
    overlap_users = sum(
        int(row["validation_target"]) in set(row["items"][1:]) for row in train
    )
    output = {
        "format_version": 1,
        "dataset": "Amazon Beauty P5",
        "max_seq_len": args.max_seq_len,
        "n_items": n_items,
        "n_users": len(train),
        "full_prefix_rows": prefix_rows,
        "train": train,
        "test": {
            "user_ids": torch.tensor(test_users, dtype=torch.long),
            "item_ids": torch.tensor(test_histories, dtype=torch.long),
            "targets": torch.tensor(test_targets, dtype=torch.long),
        },
        "raw_sha256": {
            "sequential_data.txt": sha256(sequential_path),
            "datamaps.json": sha256(datamaps_path),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    metadata = {
        "dataset": output["dataset"],
        "id_convention": "raw sequential IDs minus one; row index equals item ID",
        "n_items": n_items,
        "n_users": len(train),
        "full_prefix_rows": prefix_rows,
        "validation_target_appended_to_full_prefix": False,
        "users_with_validation_target_in_full_prefix_labels": overlap_users,
        "max_seq_len": args.max_seq_len,
        "raw_sha256": output["raw_sha256"],
        "processed_sha256": sha256(args.output),
    }
    metadata_path = args.output.with_suffix(".meta.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    if (n_items, len(train), prefix_rows, overlap_users) != (12101, 22363, 116259, 0):
        raise RuntimeError("Beauty audit differs from the verified reference")


if __name__ == "__main__":
    main()
