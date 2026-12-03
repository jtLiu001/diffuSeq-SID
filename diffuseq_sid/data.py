"""Beauty sequence loading and frozen item-to-SID lookup."""

from __future__ import annotations

import random
from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils.data import Dataset


class SeqBatch(NamedTuple):
    user_ids: Tensor
    ids: Tensor
    ids_fut: Tensor
    seq_mask: Tensor


class TokenizedSeqBatch(NamedTuple):
    user_ids: Tensor
    sem_ids: Tensor
    sem_ids_fut: Tensor
    seq_mask: Tensor
    token_type_ids: Tensor
    token_type_ids_fut: Tensor


def batch_to(batch: SeqBatch, device: torch.device) -> SeqBatch:
    return SeqBatch(*(value.to(device) for value in batch))


class FrozenSidTokenizer:
    """Map zero-based raw item IDs to an immutable full-corpus SID table."""

    def __init__(self, cached_ids: Tensor) -> None:
        if cached_ids.ndim != 2 or cached_ids.dtype != torch.long:
            raise ValueError("cached_ids must be a long tensor [items, SID width]")
        self.cached_ids = cached_ids

    @property
    def sem_ids_dim(self) -> int:
        return self.cached_ids.shape[1]

    @torch.no_grad()
    def __call__(self, batch: SeqBatch) -> TokenizedSeqBatch:
        batch_size, history_length = batch.ids.shape
        width = self.sem_ids_dim

        def lookup(ids: Tensor) -> Tensor:
            values = self.cached_ids[ids.clamp_min(0).reshape(-1)]
            return values.reshape(ids.shape[0], ids.shape[1] * width)

        sem_ids = lookup(batch.ids)
        seq_mask = batch.seq_mask.repeat_interleave(width, dim=1)
        sem_ids = sem_ids.masked_fill(~seq_mask, -1)
        sem_ids_fut = lookup(batch.ids_fut)
        token_type_ids = torch.arange(width, device=sem_ids.device).repeat(
            batch_size, history_length
        )
        token_type_ids_fut = torch.arange(width, device=sem_ids.device).repeat(batch_size, 1)
        return TokenizedSeqBatch(
            user_ids=batch.user_ids,
            sem_ids=sem_ids,
            sem_ids_fut=sem_ids_fut,
            seq_mask=seq_mask,
            token_type_ids=token_type_ids,
            token_type_ids_fut=token_type_ids_fut,
        )


def load_beauty_data(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("format_version") != 1:
        raise ValueError("Unsupported Beauty sequence format")
    return data


class FullPrefixSeqData(Dataset):
    """Expand every training prefix without appending the validation target."""

    def __init__(self, rows, max_seq_len: int = 20) -> None:
        self.max_seq_len = max_seq_len
        self.examples = []
        for row in rows:
            user = int(row["user_id"])
            # The legacy non-subsampled source keeps only the last 20 train items
            # before FullPrefixSeqData expands them.
            items = [int(item) for item in row["items"][-max_seq_len:]]
            for target_index in range(1, len(items)):
                history = tuple(items[:target_index][-max_seq_len:])
                self.examples.append((user, history, items[target_index]))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        user, history, target = self.examples[index]
        ids = torch.tensor(
            list(history) + [-1] * (self.max_seq_len - len(history)), dtype=torch.long
        )
        return SeqBatch(
            user_ids=torch.tensor(user, dtype=torch.long),
            ids=ids,
            ids_fut=torch.tensor([target], dtype=torch.long),
            seq_mask=ids >= 0,
        )


class BeautyTestData(Dataset):
    def __init__(self, test) -> None:
        self.user_ids = test["user_ids"].long()
        self.item_ids = test["item_ids"].long()
        self.targets = test["targets"].long()
        if not (len(self.user_ids) == len(self.item_ids) == len(self.targets)):
            raise ValueError("Invalid test split lengths")

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, index):
        ids = self.item_ids[index]
        return SeqBatch(
            user_ids=self.user_ids[index],
            ids=ids,
            ids_fut=self.targets[index].reshape(1),
            seq_mask=ids >= 0,
        )


class RandomSubsampleSeqData(Dataset):
    """Optional fixed-audit view matching the original training subsampler."""

    def __init__(self, rows, max_seq_len: int = 20) -> None:
        self.rows = rows
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        seq = list(row["items"]) + [int(row["validation_target"])]
        start = random.randint(0, max(0, len(seq) - 3))
        end = random.randint(start + 3, start + self.max_seq_len + 1)
        sample = seq[start:end]
        history = sample[:-1]
        ids = torch.tensor(
            history + [-1] * (self.max_seq_len - len(history)), dtype=torch.long
        )
        return SeqBatch(
            user_ids=torch.tensor(int(row["user_id"]), dtype=torch.long),
            ids=ids,
            ids_fut=torch.tensor([sample[-1]], dtype=torch.long),
            seq_mask=ids >= 0,
        )
