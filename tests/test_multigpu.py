"""Tests for multi-GPU topology/cost planner, post-test adaptation tree, and EP collective symmetry."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from loopwork.backends.baseten import JobSpec, stage
from loopwork.elastic.config import ElasticLoopConfig
from loopwork.elastic.loss import elastic_step_loss, token_divergence
from loopwork.multigpu import compare_candidate_topologies, estimate_topology, recommend_post_test_plan


class _CountingLoopedDummy(nn.Module):
    """Tracks exact forward invocations and pass counts to verify multi-rank EP collective symmetry."""

    def __init__(self, vocab: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(loop_num_passes=3)
        self.emb = nn.Embedding(vocab, 16)
        self.head = nn.Linear(16, vocab, bias=False)
        self.call_passes: list[int] = []

    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        del kwargs
        k = int(self.config.loop_num_passes)
        self.call_passes.append(k)
        h = self.emb(input_ids) * (1.0 + 0.1 * k)
        return SimpleNamespace(logits=self.head(h))


def test_chunked_token_divergence_matches_unchunked_fp32() -> None:
    torch.manual_seed(7)
    s = torch.randn(37, 64, dtype=torch.bfloat16, requires_grad=True)
    t = torch.randn(37, 64, dtype=torch.bfloat16)
    d_full = token_divergence(s, t, kind="reverse_kl", temperature=1.5, chunk_tokens=1024)
    d_chunk = token_divergence(s, t, kind="reverse_kl", temperature=1.5, chunk_tokens=8)
    assert torch.allclose(d_full, d_chunk, atol=1e-6)


def test_ep_collective_symmetry_runs_teacher_and_all_passes_even_on_empty_mask() -> None:
    # Simulate Rank 0 (has supervised tokens) vs Rank 1 (all -100 masked tokens) under EP4 `all_passes`.
    # Both ranks MUST invoke the exact same sequence of forward pass depths `(3, 1, 2, 3, 4)` so DeepEP
    # all-to-all dispatches never deadlock!
    cfg = ElasticLoopConfig(passes=(1, 2, 3, 4), teacher_passes=3, step_mode="all_passes", distill_alpha=0.5)
    ids = torch.randint(0, 32, (2, 8))

    rank0_model = _CountingLoopedDummy()
    rank1_model = _CountingLoopedDummy()
    labels_rank0 = ids.clone()
    labels_rank1 = torch.full_like(ids, -100)  # 0 supervised tokens!

    out0 = elastic_step_loss(rank0_model, ids, labels_rank0, cfg, student_k=2)
    out1 = elastic_step_loss(rank1_model, ids, labels_rank1, cfg, student_k=2)

    assert rank0_model.call_passes == [3, 1, 2, 3, 4]
    assert rank1_model.call_passes == [3, 1, 2, 3, 4]
    assert out0.n_tokens > 0 and out1.n_tokens == 0
    out0.total.backward()
    out1.total.backward()


def test_multigpu_cost_sweet_spot_and_oom_detection() -> None:
    h100_1 = estimate_topology("H100", 1, seq_len=8192)
    h200_1 = estimate_topology("H200", 1, seq_len=8192)
    h100_4_iso = estimate_topology("H100", 4, seq_len=8192, all_passes_deepsup=False, expert_lora=False)
    h100_4_full = estimate_topology("H100", 4, seq_len=8192, all_passes_deepsup=True, expert_lora=True)

    assert not h100_1.fits_vram  # 1x 80GB H100 OOMs at 8k bf16 EP1
    assert h200_1.fits_vram
    assert h100_4_iso.fits_vram and h100_4_full.fits_vram
    # 4x H100 EP4 iso-run is both >=3.5x faster AND cheaper in total USD than 1x H200 EP1
    assert h100_4_iso.wall_hours_300_steps < h200_1.wall_hours_300_steps / 3.5
    assert h100_4_iso.total_usd_300_steps < h200_1.total_usd_300_steps
    assert len(compare_candidate_topologies()) >= 6

    with pytest.raises(ValueError, match="EP >= 2"):
        estimate_topology("H200", 1, expert_mode="frozen_nvfp4_mxfp8")


def test_post_test_adaptation_decision_tree() -> None:
    plan_full = recommend_post_test_plan(
        e1_k3_minus_k1_acc=0.14,
        e2_smoke_attn_gap_to_k3=0.05,
        pass1_to_pass2_kl_nats=0.45,
        multi_gpu_available=True,
    )
    assert "ep4" in plan_full.recommended_config
    assert plan_full.step_mode == "all_passes"
    assert any("expert_lora" in t for t in plan_full.trainable_targets)
    assert any("message_gates" in t for t in plan_full.trainable_targets)

    plan_flat = recommend_post_test_plan(
        e1_k3_minus_k1_acc=0.005,
        e2_smoke_attn_gap_to_k3=0.0,
        pass1_to_pass2_kl_nats=0.05,
    )
    assert "grpo" in plan_flat.recommended_config


def test_baseten_multigpu_staging_uses_torchrun_or_halo_launch() -> None:
    b_tr = stage(JobSpec("test-ep4-torchrun", ("e1",), gpu="H100", count=4))
    cfg_tr = (b_tr / "config.py").read_text()
    assert "count=4" in cfg_tr and "torchrun --standalone --nproc_per_node=4" in cfg_tr

    b_halo = stage(
        JobSpec(
            "test-ep4-halo",
            ("sft", "configs/inkling2-mini-ep4-expert-lora.yaml"),
            gpu="H100",
            count=4,
            use_halo_cli=True,
        )
    )
    cfg_halo = (b_halo / "config.py").read_text()
    assert "halo launch sft configs/inkling2-mini-ep4-expert-lora.yaml --nproc 4" in cfg_halo
