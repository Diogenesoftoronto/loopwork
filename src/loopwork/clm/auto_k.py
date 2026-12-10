"""Learned Auto-k depth router trained with time- / latency-adjusted rewards.

Given pass-1 features (entropy, top-1 confidence, top-1/top-2 margin, and optionally a compact
projection of the k=1 hidden state), `LearnedAutoKRouter` outputs a categorical policy `pi(k | x)`
over loop depths `k in ks` (e.g. `{1, 2, 3, 4}`).

It maximizes the exact expected latency-adjusted reward:

    R(x, k) = accuracy(x, k)
              - brier_weight * brier(x, k)
              - latency_penalty * (latency_ms(k) / max_latency_ms)
              - deadline_penalty * max(0, (latency_ms(k) - budget_ms) / budget_ms)

Because `|ks|` is small (4 depths), the expectation over `k ~ pi(k | x)` is computed analytically
with zero REINFORCE variance, plus an entropy bonus to prevent premature policy collapse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from loopwork.arena.agentic_e8 import aa_decision_score


@dataclass(slots=True, frozen=True)
class LatencyRewardConfig:
    """Time- and calibration-adjusted reward weights for Auto-k depth routing."""

    ks: tuple[int, ...] = (1, 2, 3, 4)
    #: Relative wall-clock cost per pass (default: Inkling-2-Mini layer calls 12 + 12*k -> 24, 36, 48, 60).
    pass_latencies_ms: tuple[float, ...] = (24.0, 36.0, 48.0, 60.0)
    #: "proper": quality = 1 - Brier/2, a proper scoring rule, so the router prefers the depth whose
    #: probabilities are most accurate *and* calibrated (pass the multiclass Brier/2 in [0, 1], see
    #: `multiclass_brier`). "legacy": hits - brier_weight * brier (the E4 runs in the paper).
    quality: str = "proper"
    brier_weight: float = 0.25
    latency_penalty: float = 0.15
    budget_ms: float | None = None
    deadline_penalty: float = 0.50
    entropy_coef: float = 0.01


def extract_pass1_features(probs_k1: torch.Tensor, hidden_k1: torch.Tensor | None = None) -> torch.Tensor:
    """Build `[N, F]` routing features observed after the cheap `k=1` pass (no extra forward pass).

    Always includes 6 calibrated uncertainty statistics:
      `[top1_prob, margin_12, norm_entropy, prob_std, p_max_sq, min_prob]`
    plus an optional L2-normalized pooled hidden state from `k=1`.
    """
    p = probs_k1.float().clamp(min=1e-7, max=1.0)
    p = p / p.sum(dim=-1, keepdim=True)
    top2 = torch.topk(p, k=min(2, p.size(-1)), dim=-1).values
    top1 = top2[:, 0:1]
    margin = (top2[:, 0:1] - top2[:, 1:2]) if top2.size(-1) >= 2 else top1
    max_ent = float(np.log(max(2, p.size(-1))))
    norm_ent = -(p * p.log()).sum(dim=-1, keepdim=True) / max_ent
    p_std = p.std(dim=-1, keepdim=True, unbiased=False)
    p_min = p.min(dim=-1, keepdim=True).values
    stats = torch.cat([top1, margin, norm_ent, p_std, top1 * top1, p_min], dim=-1)
    if hidden_k1 is None:
        return stats
    h_norm = F.normalize(hidden_k1.float(), dim=-1)
    return torch.cat([stats, h_norm], dim=-1)


def multiclass_brier(probs: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    """`[N]` multiclass Brier score / 2 in [0, 1] (0 = certain and right): a proper scoring rule."""
    onehot = F.one_hot(gold.long(), num_classes=probs.size(-1)).to(probs.dtype)
    return 0.5 * ((probs - onehot) ** 2).sum(dim=-1)


def compute_latency_adjusted_rewards(
    hits_by_k: torch.Tensor,
    brier_by_k: torch.Tensor,
    cfg: LatencyRewardConfig,
) -> torch.Tensor:
    """Compute `[N, K]` reward matrix combining correctness, Brier calibration, and latency cost."""
    lat = torch.tensor(cfg.pass_latencies_ms, dtype=torch.float32, device=hits_by_k.device)
    if lat.numel() != hits_by_k.size(-1):
        raise ValueError(f"Expected {hits_by_k.size(-1)} pass latencies, got {lat.numel()}")
    norm_lat = lat / lat.max().clamp_min(1e-6)
    if cfg.quality == "proper":
        quality = 1.0 - brier_by_k.float()
    elif cfg.quality == "legacy":
        quality = hits_by_k.float() - cfg.brier_weight * brier_by_k.float()
    else:
        raise ValueError(f"unknown quality {cfg.quality!r}")
    reward = quality - cfg.latency_penalty * norm_lat.unsqueeze(0)
    if cfg.budget_ms is not None and cfg.budget_ms > 0:
        overrun = torch.clamp((lat - cfg.budget_ms) / cfg.budget_ms, min=0.0)
        reward = reward - cfg.deadline_penalty * overrun.unsqueeze(0)
    return reward


class LearnedAutoKRouter(nn.Module):
    """Lightweight depth router `f(pass1_features) -> logits over k in ks`."""

    def __init__(self, in_dim: int, n_depths: int = 4, hidden_dim: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_depths = n_depths
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_depths),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats.float())

    @torch.no_grad()
    def select_depth_indices(self, feats: torch.Tensor) -> torch.Tensor:
        return self.forward(feats).argmax(dim=-1)


@dataclass(slots=True)
class AutoKEvalResult:
    label: str
    latency_penalty: float
    accuracy: float
    brier: float
    aa_decision_score: float
    mean_k: float
    mean_latency_ms: float
    mean_reward: float
    depth_distribution: dict[int, float]


def evaluate_router(
    router: LearnedAutoKRouter,
    feats: torch.Tensor,
    hits_by_k: torch.Tensor,
    brier_by_k: torch.Tensor,
    cfg: LatencyRewardConfig,
    *,
    label: str = "auto-k-learned",
) -> AutoKEvalResult:
    """Evaluate a trained router on held-out items across all candidate loop depths."""
    router.eval()
    with torch.no_grad():
        idx = router.select_depth_indices(feats)
        rows = torch.arange(feats.size(0), device=feats.device)
        sel_hits = hits_by_k[rows, idx].float()
        sel_brier = brier_by_k[rows, idx].float()
        rewards = compute_latency_adjusted_rewards(hits_by_k, brier_by_k, cfg)[rows, idx]
        lat = torch.tensor(cfg.pass_latencies_ms, dtype=torch.float32, device=feats.device)[idx]
        ks_t = torch.tensor(cfg.ks, dtype=torch.float32, device=feats.device)[idx]
        acc = float(sel_hits.mean().item())
        brier = float(sel_brier.mean().item())
        dist = {int(k): float((idx == i).float().mean().item()) for i, k in enumerate(cfg.ks)}
        return AutoKEvalResult(
            label=label,
            latency_penalty=cfg.latency_penalty,
            accuracy=acc,
            brier=brier,
            aa_decision_score=aa_decision_score(acc, brier),
            mean_k=float(ks_t.mean().item()),
            mean_latency_ms=float(lat.mean().item()),
            mean_reward=float(rewards.mean().item()),
            depth_distribution=dist,
        )


def train_auto_k_router(
    train_feats: torch.Tensor,
    train_hits_by_k: torch.Tensor,
    train_brier_by_k: torch.Tensor,
    cfg: LatencyRewardConfig,
    *,
    seed: int = 0,
    steps: int = 250,
    lr: float = 3e-3,
    val_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    log_every: int = 10,
    history: list[dict[str, float]] | None = None,
) -> LearnedAutoKRouter:
    """Train `LearnedAutoKRouter` via exact expected latency-adjusted reward maximization."""
    torch.manual_seed(seed)
    n_depths = len(cfg.ks)
    router = LearnedAutoKRouter(in_dim=train_feats.size(-1), n_depths=n_depths)
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-4)
    rewards = compute_latency_adjusted_rewards(train_hits_by_k, train_brier_by_k, cfg)
    lat = torch.tensor(cfg.pass_latencies_ms, dtype=torch.float32, device=train_feats.device)
    ks_t = torch.tensor(cfg.ks, dtype=torch.float32, device=train_feats.device)

    router.train()
    for step in range(1, steps + 1):
        opt.zero_grad()
        logits = router(train_feats)
        pi = F.softmax(logits, dim=-1)
        log_pi = F.log_softmax(logits, dim=-1)
        exp_reward = (pi * rewards).sum(dim=-1).mean()
        entropy = -(pi * log_pi).sum(dim=-1).mean()
        loss = -(exp_reward + cfg.entropy_coef * entropy)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(router.parameters(), max_norm=2.0).item())
        opt.step()
        sched.step()

        if history is not None and (step == 1 or step % log_every == 0 or step == steps):
            rec: dict[str, float] = {
                "step": float(step),
                "train/autok_reward": float(exp_reward.item()),
                "train/autok_entropy": float(entropy.item()),
                "train/autok_mean_k": float((pi * ks_t).sum(dim=-1).mean().item()),
                "train/autok_mean_ms": float((pi * lat).sum(dim=-1).mean().item()),
                "train/autok_grad_norm": grad_norm,
            }
            if val_pack is not None:
                vf, vh, vb = val_pack
                ev = evaluate_router(router, vf, vh, vb, cfg)
                rec["val/autok_acc"] = ev.accuracy
                rec["val/autok_brier"] = ev.brier
                rec["val/autok_aa_score"] = ev.aa_decision_score
                rec["val/autok_mean_k"] = ev.mean_k
                rec["val/autok_mean_ms"] = ev.mean_latency_ms
                rec["val/autok_reward"] = ev.mean_reward
                router.train()
            history.append(rec)

    return router.eval()


def pareto_sweep_auto_k(
    train_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    ks: Sequence[int] = (1, 2, 3, 4),
    pass_latencies_ms: Sequence[float] = (24.0, 36.0, 48.0, 60.0),
    penalties: Sequence[float] = (0.0, 0.05, 0.15, 0.30, 0.60),
    seed: int = 0,
    steps: int = 250,
) -> list[AutoKEvalResult]:
    """Trace the learned Auto-k accuracy-vs-latency Pareto frontier + random-reward control."""
    train_feats, train_hits, train_brier = train_pack
    val_feats, val_hits, val_brier = val_pack
    results: list[AutoKEvalResult] = []
    for lam in penalties:
        cfg = LatencyRewardConfig(ks=tuple(ks), pass_latencies_ms=tuple(pass_latencies_ms), latency_penalty=lam)
        router = train_auto_k_router(train_feats, train_hits, train_brier, cfg, seed=seed, steps=steps)
        results.append(evaluate_router(router, val_feats, val_hits, val_brier, cfg, label=f"auto-k (λ={lam:.2f})"))

    # Dead-fish control: shuffle rewards across depths so router learns noise
    g = torch.Generator().manual_seed(seed + 99)
    perm = torch.randperm(train_hits.size(0), generator=g)
    ctrl_cfg = LatencyRewardConfig(ks=tuple(ks), pass_latencies_ms=tuple(pass_latencies_ms), latency_penalty=0.15)
    ctrl_router = train_auto_k_router(
        train_feats, train_hits[perm], train_brier[perm], ctrl_cfg, seed=seed, steps=steps
    )
    results.append(
        evaluate_router(ctrl_router, val_feats, val_hits, val_brier, ctrl_cfg, label="auto-k-ctrl (shuffled-rewards)")
    )
    return results
