"""Unit and dead-fish verification tests for `loopwork.rl` (Compute-Aware Loop-GRPO)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from loopwork.rl import (
    LoopGRPOConfig,
    OfflineRolloutCandidate,
    clamp_negative_advantage_logps,
    compute_group_advantages,
    compute_loop_reward,
    format_halo_offline_grpo_row,
    grpo_step_loss,
    schulman_k3_kl,
    write_halo_offline_grpo_jsonl,
)
from loopwork.rl.grpo import AdvantageMethod


@pytest.mark.parametrize("method", ["z_norm", "rloo", "quantile_norm", "minmax"])
def test_degenerate_zero_spread_groups_produce_exact_zero_advantage(method: AdvantageMethod) -> None:
    # Dead-fish check: all-fail (0,0,0,0) and all-pass (1,1,1,1) groups must carry zero gradient signal.
    rewards = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    adv, valid = compute_group_advantages(rewards, group_size=4, method=method)
    assert torch.all(adv == 0.0)
    assert not bool(valid.any())


@pytest.mark.parametrize("method", ["z_norm", "rloo", "quantile_norm", "minmax"])
def test_group_advantages_center_and_preserve_ordering(method: AdvantageMethod) -> None:
    rewards = torch.tensor([0.1, 0.4, 0.7, 1.0])
    adv, valid = compute_group_advantages(rewards, group_size=4, method=method)
    assert bool(valid.all())
    assert abs(float(adv.sum().item())) < 1e-5
    assert bool(torch.all(adv[1:] > adv[:-1]))


def test_loop_cost_reward_prefers_shallow_when_equally_correct_and_deep_when_needed() -> None:
    # Case 1: Easy prompt where k=1..4 are all correct -> k=1 strictly dominates k=4
    easy_r = compute_loop_reward(
        torch.tensor([1.0, 1.0, 1.0, 1.0]),
        torch.tensor([1, 2, 3, 4]),
        loop_cost_penalty=0.03,
    )
    assert float(easy_r[0]) > float(easy_r[1]) > float(easy_r[2]) > float(easy_r[3])

    # Case 2: Hard multi-hop prompt where k=1,2 fail and k=3,4 succeed -> k=3 strictly beats k=1,2 and k=4
    hard_r = compute_loop_reward(
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
        torch.tensor([1, 2, 3, 4]),
        loop_cost_penalty=0.03,
    )
    assert float(hard_r[2]) > float(hard_r[3]) > float(hard_r[0])


def test_schulman_k3_kl_nonnegative_and_zero_at_reference() -> None:
    lp = torch.tensor([[-0.3, -1.2], [-2.5, -0.1]], requires_grad=True)
    kl_same = schulman_k3_kl(lp, lp.detach())
    assert torch.allclose(kl_same, torch.zeros_like(kl_same), atol=1e-6)

    ref_far = lp.detach() + 12.0  # exceeds 5-nat cap
    kl_far = schulman_k3_kl(lp, ref_far)
    assert bool((kl_far >= 0.0).all())
    kl_far.sum().backward()
    assert lp.grad is not None and bool(torch.isfinite(lp.grad).all())


def test_negative_advantage_clamp_stops_gradient_below_floor() -> None:
    # Token already at logp = -4.0 (< min_log_prob = -2.5) with negative advantage must get 0 PG push!
    raw_lp = torch.tensor([[-4.0], [-0.4]], requires_grad=True)
    adv = torch.tensor([-1.5, 1.5])
    clamped = clamp_negative_advantage_logps(raw_lp, adv, min_log_prob=-2.5)
    loss = -(clamped * adv.unsqueeze(1)).sum()
    loss.backward()
    assert raw_lp.grad is not None
    assert float(raw_lp.grad[0, 0].item()) == 0.0
    assert float(raw_lp.grad[1, 0].item()) < 0.0


def test_grpo_step_loss_pushes_up_positive_and_down_negative_actions() -> None:
    logits = torch.zeros((4, 3), requires_grad=True)
    logp = torch.log_softmax(logits, dim=-1)
    chosen = torch.tensor([[0], [1], [2], [0]])
    sel_lp = logp.gather(1, chosen)
    ref_lp = sel_lp.detach().clone()
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0])

    cfg = LoopGRPOConfig(group_size=4, pg_formulation="prob_weighted", kl_beta=0.04, loss_type="grpo")
    out = grpo_step_loss(sel_lp, torch.ones_like(sel_lp), rewards, cfg, ref_logps=ref_lp)
    out.loss.backward()
    assert logits.grad is not None
    # Row 0 had highest reward (action 0) -> gradient wrt logits[0, 0] is negative (descent increases logit[0,0])
    assert float(logits.grad[0, 0].item()) < 0.0
    # Row 1 had negative advantage (action 1) -> gradient wrt logits[1, 1] is positive (descent decreases logit[1,1])
    assert float(logits.grad[1, 1].item()) > 0.0


def test_halo_offline_grpo_jsonl_export(tmp_path: Path) -> None:
    row = format_halo_offline_grpo_row(
        "Compute 17 + 28 mod 97",
        [
            OfflineRolloutCandidate("45", passes=1, task_correct=1.0, wc_verdict=1.0),
            OfflineRolloutCandidate("44", passes=1, task_correct=0.0, wc_verdict=1.0),
            OfflineRolloutCandidate("45", passes=3, task_correct=1.0, wc_verdict=1.0),
            OfflineRolloutCandidate("12", passes=4, task_correct=0.0, wc_verdict=0.0),
        ],
        loop_cost_penalty=0.03,
        wc_weight=0.5,
    )
    out_file = tmp_path / "offline_grpo.jsonl"
    n = write_halo_offline_grpo_jsonl([row], out_file)
    assert n == 1
    assert row["rewards"][0] > row["rewards"][2] > row["rewards"][1] > row["rewards"][3]
