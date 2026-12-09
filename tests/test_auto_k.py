"""Unit tests for LearnedAutoKRouter trained with time-/latency-adjusted rewards."""

from __future__ import annotations

import torch

from loopwork.clm.auto_k import (
    LatencyRewardConfig,
    compute_latency_adjusted_rewards,
    evaluate_router,
    extract_pass1_features,
    pareto_sweep_auto_k,
    train_auto_k_router,
)


def _synthetic_easy_hard_dataset(n: int = 80, seed: int = 0):
    """Half easy items (solved at k=1 with high confidence), half hard items (need k=3, uncertain at k=1)."""
    g = torch.Generator().manual_seed(seed)
    half = n // 2
    # Pass-1 probabilities: easy items are peaked (~0.90), hard items are uncertain (~0.30)
    p_easy = torch.tensor([[0.90, 0.04, 0.03, 0.03]]).repeat(half, 1)
    p_hard = torch.tensor([[0.30, 0.27, 0.23, 0.20]]).repeat(n - half, 1)
    p_k1 = torch.cat([p_easy, p_hard], dim=0) + 0.01 * torch.rand((n, 4), generator=g)
    p_k1 = p_k1 / p_k1.sum(dim=-1, keepdim=True)
    feats = extract_pass1_features(p_k1)

    hits = torch.zeros((n, 4), dtype=torch.float32)
    brier = torch.full((n, 4), 0.35, dtype=torch.float32)
    # Easy items: right at all k=1..4 with low brier
    hits[:half, :] = 1.0
    brier[:half, :] = 0.02
    # Hard items: wrong at k=1,2; right at k=3,4 (k=3 is faster than k=4!)
    hits[half:, 2:] = 1.0
    brier[half:, 2:] = 0.05
    return feats, hits, brier


def test_auto_k_learns_easy_k1_and_hard_k3() -> None:
    tr_f, tr_h, tr_b = _synthetic_easy_hard_dataset(120, seed=1)
    va_f, va_h, va_b = _synthetic_easy_hard_dataset(80, seed=2)
    cfg = LatencyRewardConfig(ks=(1, 2, 3, 4), pass_latencies_ms=(24.0, 36.0, 48.0, 60.0), latency_penalty=0.20)
    hist: list[dict[str, float]] = []
    router = train_auto_k_router(tr_f, tr_h, tr_b, cfg, seed=0, steps=200, val_pack=(va_f, va_h, va_b), history=hist)
    ev = evaluate_router(router, va_f, va_h, va_b, cfg)
    assert ev.accuracy >= 0.95
    assert 1.7 <= ev.mean_k <= 2.3  # ~half k=1, half k=3 -> mean k ~ 2.0!
    assert ev.mean_latency_ms < 42.0  # strictly faster than fixed k=3 (48ms)
    assert len(hist) >= 10
    assert "val/autok_reward" in hist[-1]


def test_hard_deadline_penalty_respects_budget() -> None:
    _tr_f, tr_h, tr_b = _synthetic_easy_hard_dataset(100, seed=3)
    cfg = LatencyRewardConfig(
        ks=(1, 2, 3, 4),
        pass_latencies_ms=(20.0, 35.0, 60.0, 95.0),
        latency_penalty=0.10,
        budget_ms=40.0,
        deadline_penalty=2.0,
    )
    rewards = compute_latency_adjusted_rewards(tr_h, tr_b, cfg)
    # Any depth exceeding 40ms gets strongly penalized
    assert float(rewards[:, 3].mean()) < float(rewards[:, 0].mean())


def test_pareto_sweep_tracks_latency_tradeoff() -> None:
    tr_f, tr_h, tr_b = _synthetic_easy_hard_dataset(100, seed=4)
    va_f, va_h, va_b = _synthetic_easy_hard_dataset(60, seed=5)
    sweep = pareto_sweep_auto_k((tr_f, tr_h, tr_b), (va_f, va_h, va_b), penalties=(0.0, 0.20, 0.90), steps=150)
    assert len(sweep) == 4  # 3 penalties + 1 shuffled-reward control
    # High latency penalty should spend less latency than zero penalty
    assert sweep[2].mean_latency_ms <= sweep[0].mean_latency_ms
