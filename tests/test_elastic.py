"""Tests (including dead-fish invariants) for elastic loop-depth self-distillation (E2)."""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from loopwork.elastic import (
    ElasticLoopConfig,
    PassSchedule,
    elastic_step_loss,
    loop_passes,
    token_divergence,
)
from loopwork.evals.tiny import VOCAB, tiny_mini


def test_loop_passes_restores_on_error_and_fails_loud_on_non_looped() -> None:
    model = tiny_mini(passes=3)
    with pytest.raises(RuntimeError), loop_passes(model, 5):
        assert model.config.loop_num_passes == 5
        raise RuntimeError("boom")
    assert model.config.loop_num_passes == 3

    with pytest.raises(ValueError, match="loop_num_passes"), loop_passes(torch.nn.Linear(4, 4), 2):
        pass


def test_pass_schedule_deterministic_and_matches_weights() -> None:
    cfg = ElasticLoopConfig(passes=(1, 2, 3, 4), weights=(1.0, 2.0, 4.0, 1.0), seed=42)
    a, b = PassSchedule(cfg), PassSchedule(cfg)
    seq_a = [a.sample(step, micro) for step in range(400) for micro in (0, 1)]
    seq_b = [b.sample(step, micro) for step in range(400) for micro in (0, 1)]
    assert seq_a == seq_b  # every rank gets identical k with no NCCL collective
    counts = Counter(seq_a)
    assert counts[3] > counts[2] > counts[1]  # respects 4:2:1 weighting


@pytest.mark.parametrize("kind", ["forward_kl", "reverse_kl", "jsd"])
def test_token_divergence_gibbs_inequality(kind) -> None:
    torch.manual_seed(0)
    a = torch.randn(16, 64)
    b = torch.randn(16, 64)
    same = token_divergence(a, a, kind=kind, temperature=1.5)
    diff = token_divergence(a, b, kind=kind, temperature=1.5)
    assert torch.allclose(same, torch.zeros_like(same), atol=1e-6)
    assert bool((diff > 0).all())


def test_elastic_step_loss_on_tiny_inkling_deadfish_and_grad() -> None:
    model = tiny_mini(passes=3).train()
    x = torch.randint(1, VOCAB, (2, 12))
    labels = x.clone()
    labels[:, :4] = -100

    # Dead-fish invariant: same k and no adapter disable => student == teacher => KL == 0.
    cfg_same = ElasticLoopConfig(passes=(3,), teacher_passes=3, disable_adapter_for_teacher=False, distill_alpha=0.5)
    out_same = elastic_step_loss(model, x, labels, cfg_same, student_k=3)
    assert float(out_same.distill) < 1e-5
    assert model.config.loop_num_passes == 3

    # Real elastic step: student k=1 vs teacher k=3 => positive KL and gradients flow.
    cfg_el = ElasticLoopConfig(
        passes=(1, 2, 3, 4), teacher_passes=3, disable_adapter_for_teacher=False, distill_alpha=0.5
    )
    out_el = elastic_step_loss(model, x, labels, cfg_el, student_k=1)
    assert float(out_el.distill) > 1e-6
    assert out_el.n_tokens == 2 * 8
    out_el.total.backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert grads and sum(grads) > 0.0
    assert model.config.loop_num_passes == 3  # cleanly restored

    # Control arm: distill_alpha=0 skips teacher and yields distill=0.
    cfg_ctrl = ElasticLoopConfig(passes=(3,), teacher_passes=3, distill_alpha=0.0)
    out_ctrl = elastic_step_loss(model, x, labels, cfg_ctrl, student_k=3)
    assert float(out_ctrl.distill) == 0.0
