"""Validate existing item features or reproduce the original Beauty text encoding."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffuseq_sid.runtime import sha256
from diffuseq_sid.tokenizer.features import load_item_features


def encode_raw_beauty(raw_dir, model_name, batch_size):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("Raw text encoding requires: pip install sentence-transformers") from error
    datamaps = json.loads((raw_dir / "datamaps.json").read_text(encoding="utf-8"))
    rows = []
    with gzip.open(raw_dir / "meta.json.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["asin"] in datamaps["item2id"]:
                row = dict(row)
                row["_item_id"] = int(datamaps["item2id"][row["asin"]]) - 1
                rows.append(row)
    rows.sort(key=lambda row: row["_item_id"])
    n_items = len(datamaps["item2id"])
    if [row["_item_id"] for row in rows] != list(range(n_items)):
        raise ValueError("Metadata does not contain exactly one row for every mapped Beauty item")
    sentences = []
    for row in rows:
        brand = row.get("brand") if row.get("brand") is not None else "Unknown"
        sentences.append(
            "Title: " + str(row.get("title")) + "; "
            + "Brand: " + str(brand) + "; "
            + "Categories: " + str(row["categories"][0]) + "; "
            + "Price: " + str(row.get("price")) + "; "
        )
    model = SentenceTransformer(model_name)
    features = model.encode(
        sentences=sentences, batch_size=batch_size, show_progress_bar=True,
        convert_to_tensor=True,
    ).cpu().numpy()
    return features, n_items


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Existing .npy/.npz/.pt feature matrix")
    source.add_argument("--raw-dir", type=Path, help="Directory containing meta.json.gz and datamaps.json")
    parser.add_argument("--output", type=Path, default=Path("data/processed/beauty_item_features.npy"))
    parser.add_argument("--text-model", default="sentence-transformers/sentence-t5-xl")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--input-dim", type=int, default=768)
    args = parser.parse_args()
    if args.input:
        features = load_item_features(args.input, args.input_dim).numpy()
        source_name = args.input.name
    else:
        features, _ = encode_raw_beauty(args.raw_dir, args.text_model, args.batch_size)
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != args.input_dim:
            raise ValueError(f"Expected [num_items, {args.input_dim}], got {features.shape}")
        if not np.isfinite(features).all():
            raise ValueError("Item features contain NaN or Inf")
        source_name = args.text_model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, features, allow_pickle=False)
    metadata = {
        "n_items": int(features.shape[0]), "feature_dim": int(features.shape[1]),
        "id_convention": "row index equals zero-based raw item ID",
        "source": source_name, "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
