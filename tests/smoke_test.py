"""Dependency-light numerical and real-asset smoke tests."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffuseq_sid.data import (
    FrozenSidTokenizer, FullPrefixSeqData, SeqBatch, batch_to, load_beauty_data,
)
from diffuseq_sid.joint_ce import joint_ce_step, sample_joint_ce
from diffuseq_sid.model import DiffusionSidModel, GaussianSidDiffusion
from diffuseq_sid.partial_context import (
    compatibility_mask, level_log_scores, partial_context_step,
    sample_partial_context, sample_reveal_mask,
)
from diffuseq_sid.runtime import load_frozen_asset


def synthetic_setup(device):
    torch.manual_seed(71)
    cached_ids = torch.tensor([
        [index % 4, (index // 4) % 4, (index * 3) % 4, index]
        for index in range(16)
    ], dtype=torch.long, device=device)
    raw = SeqBatch(
        user_ids=torch.arange(4, device=device),
        ids=torch.tensor([[0, 1, 2, -1], [3, 4, 5, 6], [7, 8, -1, -1], [9, 10, 11, 12]], device=device),
        ids_fut=torch.tensor([[13], [14], [15], [2]], device=device),
        seq_mask=torch.tensor([
            [True, True, True, False], [True, True, True, True],
            [True, True, False, False], [True, True, True, True],
        ], device=device),
    )
    batch = FrozenSidTokenizer(cached_ids)(raw)
    model = DiffusionSidModel(
        n_items=16, codebook_size=8, n_layers=3, embedding_dim=16,
        max_history_length=4, hidden_t_dim=16, hidden_size=32,
        num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
        dropout=0.0, reveal_condition=True,
    ).to(device)
    diffusion = GaussianSidDiffusion(diffusion_steps=10, noise_schedule="trunc_lin")
    return model, diffusion, batch, cached_ids


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, diffusion, batch, cached_ids = synthetic_setup(device)
    target = batch.ids_fut[:, 0] if hasattr(batch, "ids_fut") else torch.tensor([13, 14, 15, 2], device=device)
    t = torch.randint(0, 10, (target.shape[0],), device=device)

    baseline = joint_ce_step(model, diffusion, batch, target, cached_ids, t, 91)
    empty = partial_context_step(
        model, diffusion, batch, target, cached_ids, t, 91,
        context_mode="none", x0_jitter=True,
    )
    torch.testing.assert_close(empty["x_t"], baseline["x_t"])
    torch.testing.assert_close(empty["item_logits"], baseline["item_logits"])
    torch.testing.assert_close(empty["loss"], baseline["loss"])

    mask = sample_reveal_mask(target.shape[0], 4, device, 92, visible_count=2)
    assert torch.equal(mask.sum(dim=1), torch.full_like(target, 2))
    for mode in ("clean", "renoise"):
        output = partial_context_step(
            model, diffusion, batch, target, cached_ids, t, 93,
            context_mode=mode, reveal_mask=mask,
        )
        assert torch.isfinite(output["loss"]).all()
        assert compatibility_mask(cached_ids, batch.sem_ids_fut, mask).gather(1, target[:, None]).all()
        output["loss"].mean().backward()
        for parameter in model.parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all()
        model.zero_grad(set_to_none=True)
        if mode == "clean":
            torch.testing.assert_close(output["model_input"][mask], output["clean_target"][mask])
            torch.testing.assert_close(output["model_input"][~mask], output["x_t"][~mask])
        else:
            torch.testing.assert_close(output["model_input"], output["x_t"])

    x0 = torch.randn(2, 4, 16, device=device)
    noise = torch.randn_like(x0)
    old_t = torch.full((2,), 8, dtype=torch.long, device=device)
    next_t = torch.full((2,), 3, dtype=torch.long, device=device)
    x_t = diffusion.q_sample(x0, old_t, noise)
    jumped = diffusion.ddim_next(x_t, x0, old_t, next_t)
    torch.testing.assert_close(jumped, diffusion.q_sample(x0, next_t, noise), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(diffusion.ddim_next(x_t, x0, old_t, None), x0)

    log_probability = torch.randn(2, 16, device=device).log_softmax(dim=1)
    active = cached_ids[:, 0].unique(sorted=True)
    reduced = level_log_scores(log_probability, cached_ids, active, 0)
    naive = torch.stack([
        log_probability[:, cached_ids[:, 0] == code].logsumexp(dim=1) for code in active
    ], dim=1)
    torch.testing.assert_close(reduced, naive, rtol=1e-5, atol=1e-6)

    initial = torch.randn(target.shape[0], 4, 16, device=device)
    for mode in ("clean", "renoise"):
        result = sample_partial_context(
            model, diffusion, batch, cached_ids, context_mode=mode,
            num_steps=4, beam_size=3, initial_noise=initial,
        )
        for row in range(result["top_items"].shape[0]):
            valid = result["top_items"][row] >= 0
            items = result["top_items"][row, valid]
            assert items.unique().numel() == items.numel()
            torch.testing.assert_close(result["top_codes"][row, valid], cached_ids[items])
    plain = sample_joint_ce(model, diffusion, batch, cached_ids, num_steps=4, initial_noise=initial)
    assert plain["top_items"].shape == (4, 16)

    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        path = Path(directory) / "checkpoint.pt"
        torch.save({"model": model.state_dict()}, path)
        restored = DiffusionSidModel(
            n_items=16, codebook_size=8, n_layers=3, embedding_dim=16,
            max_history_length=4, hidden_t_dim=16, hidden_size=32,
            num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
            dropout=0.0, reveal_condition=True,
        ).to(device)
        restored.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
        for left, right in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(left, right)

    data_path = ROOT / "data/processed/beauty_sequences.pt"
    asset_dir = ROOT / "assets/beauty_rqvae_50k_seed102"
    if data_path.exists() and asset_dir.exists():
        data = load_beauty_data(data_path)
        assert data["n_items"] == 12101 and data["n_users"] == 22363
        prefixes = FullPrefixSeqData(data["train"], data["max_seq_len"])
        assert len(prefixes) == data["full_prefix_rows"] == 116259
        first = prefixes[0]
        expected = data["train"][0]["items"]
        assert first.ids[0].item() == expected[0] and first.ids_fut[0].item() == expected[1]
        tokenizer, _, manifest = load_frozen_asset(asset_dir, torch.device("cpu"))
        assert tokenizer.cached_ids.shape == (12101, 4)
        assert manifest["semantic_used_codes"] == [231, 124, 80]
        tokenized = tokenizer(SeqBatch(*[value.unsqueeze(0) for value in first]))
        torch.testing.assert_close(tokenized.sem_ids_fut[0], tokenizer.cached_ids[expected[1]])
        print("REAL_BEAUTY_ASSET_SMOKE_PASSED rows=116259 items=12101 users=22363")
    print("STANDALONE_NUMERICAL_SMOKE_PASSED", flush=True)


if __name__ == "__main__":
    main()
