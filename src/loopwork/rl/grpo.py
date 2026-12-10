"""Compute-Aware Group-Relative Policy Optimization (Loop-GRPO) for looped transformers.

Matches Halo 1.3.0's `OfflineGRPOTrainer` (`halo/trainers/grpo/objective/{advantages,offline_loss}.py`):
  * critic-free group-relative advantages (`z_norm`, `rloo`, `quantile_norm`, `minmax`) + degenerate-group masking;
  * `prob_weighted` (`-(pi * A)`) and `reinforce` (`-(log pi * A)`) policy-gradient formulations;
  * negative-advantage log-prob floor (`min_log_prob`) preventing low-prob token collapse / NaNs;
  * Schulman k3 KL anchor (`exp(ref - pi) - (ref - pi) - 1`) with 5-nat log-ratio ceiling, scored with
    zero extra model VRAM by disabling PEFT adapters (or against a frozen base reference);
  * compute-penalized loop reward `R(y, k) = r_task(y) + gamma * r_wc(y) - lambda_loop * (k - 1)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

AdvantageMethod = Literal["z_norm", "rloo", "quantile_norm", "minmax"]
PGFormulation = Literal["prob_weighted", "reinforce"]
LossType = Literal["dapo", "grpo", "dr_grpo"]

STD_EPS = 1e-4
DEGENERATE_SPREAD = 1e-6
MAX_LOG_RATIO = 5.0


@dataclass(slots=True, frozen=True)
class LoopGRPOConfig:
    group_size: int = 8
    passes_choices: tuple[int, ...] = (1, 2, 3, 4)
    advantage_method: AdvantageMethod = "z_norm"
    pg_formulation: PGFormulation = "prob_weighted"
    loss_type: LossType = "grpo"
    kl_beta: float = 0.04
    min_log_prob: float | None = -2.5
    loop_cost_penalty: float = 0.03  # latency tax per extra loop (k - 1)
    wc_safety_weight: float = 0.5
    rollout_temperature: float = 1.0
    max_completion_length: int | None = None

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2 for group-relative advantages")
        if not self.passes_choices or any(k < 1 for k in self.passes_choices):
            raise ValueError("passes_choices must contain positive loop counts")
        if self.kl_beta < 0.0:
            raise ValueError("kl_beta must be >= 0")
        if self.min_log_prob is not None and self.min_log_prob > 0.0:
            raise ValueError("min_log_prob must be <= 0")
        if self.rollout_temperature <= 0.0:
            raise ValueError("rollout_temperature must be > 0")


def compute_loop_reward(
    task_correct: Tensor,
    loop_passes: Tensor,
    *,
    loop_cost_penalty: float = 0.03,
    wc_verdict: Tensor | None = None,
    wc_weight: float = 0.5,
) -> Tensor:
    """Compute scalar reward `[N]` combining task verification, optional White Circle safety, and loop latency tax.

    `task_correct` may be 0/1 correctness or, for calibrated training, any proper score in [-1, 1]
    (`loopwork.data.rewards.confidence_reward` / `brier_reward`); 0/1 is the special case of an answer
    stated with full confidence.

    On easy prompts where k=1..4 all succeed, `k=1` receives the highest reward (`1.0` vs `1.0 - 3*lambda`),
    teaching fast confident early exits. On multi-hop prompts where only `k>=3` succeeds, positive advantage
    concentrates on deeper passes (`1.0 - 2*lambda >> 0`).
    """
    r = task_correct.float() - loop_cost_penalty * (loop_passes.float() - 1.0).clamp_min(0.0)
    if wc_verdict is not None:
        r = r + wc_weight * wc_verdict.float()
    return r


def _average_ranks_1d(x: Tensor) -> Tensor:
    """1-based average ranks (matching `scipy.stats.rankdata(method='average')`) in pure PyTorch."""
    n = x.numel()
    order = torch.argsort(x)
    sorted_x = x[order]
    ranks = torch.empty(n, dtype=torch.float64, device=x.device)
    i = 0
    while i < n:
        j = i + 1
        while j < n and float(sorted_x[j].item()) == float(sorted_x[i].item()):
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def compute_group_advantages(
    rewards: Tensor,
    group_size: int,
    method: AdvantageMethod = "z_norm",
) -> tuple[Tensor, Tensor]:
    """Compute per-group advantages `[B * G]` clipped to `[-10, 10]` and non-degenerate mask `[B * G]`.

    Degenerate zero-spread groups (`max - min <= 1e-6`) receive exact `0.0` advantage so all-fail or
    all-succeed groups never amplify floating-point noise.
    """
    if rewards.numel() % group_size != 0:
        raise ValueError(f"rewards length {rewards.numel()} is not divisible by group_size {group_size}")
    if not torch.isfinite(rewards).all():
        raise ValueError("Non-finite reward encountered in GRPO group")

    grouped = rewards.to(torch.float64).view(-1, group_size)
    spread = grouped.max(dim=1, keepdim=True).values - grouped.min(dim=1, keepdim=True).values
    valid_group = spread > DEGENERATE_SPREAD

    if method == "z_norm":
        mean = grouped.mean(dim=1, keepdim=True)
        std = grouped.std(dim=1, correction=1, keepdim=True)
        adv = (grouped - mean) / (std + STD_EPS)
    elif method == "rloo":
        # Exact unbiased Leave-One-Out baseline: A_i = r_i - sum_{j != i} r_j / (G - 1)
        total = grouped.sum(dim=1, keepdim=True)
        loo_mean = (total - grouped) / max(1, group_size - 1)
        adv = grouped - loo_mean
    elif method == "minmax":
        r_min = grouped.min(dim=1, keepdim=True).values
        denom = spread.clamp_min(1e-12)
        adv = 2.0 * (grouped - r_min) / denom - 1.0
    elif method == "quantile_norm":
        rows: list[Tensor] = []
        sqrt2 = math.sqrt(2.0)
        for row in grouped:
            u = (_average_ranks_1d(row) - 0.5) / group_size
            rows.append(sqrt2 * torch.erfinv(2.0 * u - 1.0))
        adv = torch.stack(rows, dim=0)
    else:
        raise ValueError(f"Unknown advantage method: {method!r}")

    adv = torch.where(valid_group, adv, torch.zeros_like(adv))
    adv = adv.clamp(-10.0, 10.0).to(rewards.dtype)
    mask = valid_group.expand_as(grouped).reshape(-1)
    return adv.reshape(-1), mask


def clamp_negative_advantage_logps(
    token_logps: Tensor,
    advantages: Tensor,
    min_log_prob: float | None,
) -> Tensor:
    """Halo's negative-advantage log-prob floor: stops pushing already-unlikely negative tokens to `-inf`."""
    if min_log_prob is None:
        return token_logps
    neg = (advantages < 0).unsqueeze(1)
    return torch.where(neg, token_logps.clamp(min=min_log_prob), token_logps)


def schulman_k3_kl(
    token_logps: Tensor,
    ref_logps: Tensor,
    *,
    max_log_ratio: float = MAX_LOG_RATIO,
) -> Tensor:
    """Non-negative unbiased Schulman k3 KL estimator `exp(delta) - delta - 1` with Halo's detached 5-nat cap."""
    # Cap ref_logps relative to detached policy log-probs so clamped tokens preserve policy gradient flow.
    capped_ref = torch.minimum(ref_logps, token_logps.detach() + max_log_ratio)
    delta = capped_ref - token_logps
    return (torch.exp(delta) - delta - 1.0).clamp_min(0.0)


@dataclass(slots=True, frozen=True)
class GRPOLossOutput:
    loss: Tensor
    pg_loss: Tensor
    kl_loss: Tensor
    active_fraction: float
    pos_logp_mean: float
    neg_logp_mean: float


def grpo_step_loss(
    token_logps: Tensor,
    supervised_mask: Tensor,
    rewards: Tensor,
    cfg: LoopGRPOConfig,
    *,
    ref_logps: Tensor | None = None,
) -> GRPOLossOutput:
    """Compute Halo-compatible Offline/Loop-GRPO loss over `[N, T]` completion token log-probabilities."""
    if token_logps.ndim == 1:
        token_logps = token_logps.unsqueeze(1)
    if supervised_mask.ndim == 1:
        supervised_mask = supervised_mask.unsqueeze(1)
    if ref_logps is not None and ref_logps.ndim == 1:
        ref_logps = ref_logps.unsqueeze(1)

    advantages, non_degen = compute_group_advantages(rewards, cfg.group_size, cfg.advantage_method)
    clamped_logps = clamp_negative_advantage_logps(token_logps, advantages, cfg.min_log_prob)

    weights = torch.exp(clamped_logps) if cfg.pg_formulation == "prob_weighted" else clamped_logps
    pg_per_tok = -(weights * advantages.unsqueeze(1))

    if cfg.kl_beta > 0.0:
        if ref_logps is None:
            raise ValueError("ref_logps required when kl_beta > 0")
        kl_per_tok = schulman_k3_kl(token_logps, ref_logps)
        total_per_tok = pg_per_tok + cfg.kl_beta * kl_per_tok
    else:
        kl_per_tok = torch.zeros_like(pg_per_tok)
        total_per_tok = pg_per_tok

    mask = supervised_mask.float()
    group_w = 1.0 / float(cfg.group_size)
    row_counts = mask.sum(dim=1).clamp_min(1.0)

    if cfg.loss_type == "grpo":
        row_total = (total_per_tok * mask).sum(dim=1) / row_counts
        row_pg = (pg_per_tok * mask).sum(dim=1) / row_counts
        row_kl = (kl_per_tok * mask).sum(dim=1) / row_counts
        denom = max(1.0, token_logps.size(0) * group_w)
        loss = (row_total * group_w).sum() / denom
        pg_loss = (row_pg * group_w).sum() / denom
        kl_loss = (row_kl * group_w).sum() / denom
    elif cfg.loss_type == "dapo":
        denom = (mask.sum(dim=1) * group_w).sum().clamp_min(1.0)
        loss = (total_per_tok * mask * group_w).sum() / denom
        pg_loss = (pg_per_tok * mask * group_w).sum() / denom
        kl_loss = (kl_per_tok * mask * group_w).sum() / denom
    elif cfg.loss_type == "dr_grpo":
        if cfg.max_completion_length is None or cfg.max_completion_length <= 0:
            raise ValueError("dr_grpo requires positive max_completion_length")
        denom = max(1.0, token_logps.size(0) * group_w * cfg.max_completion_length)
        loss = (total_per_tok * mask * group_w).sum() / denom
        pg_loss = (pg_per_tok * mask * group_w).sum() / denom
        kl_loss = (kl_per_tok * mask * group_w).sum() / denom
    else:
        raise ValueError(f"Unknown loss_type: {cfg.loss_type!r}")

    pos_mask = advantages > 0
    neg_mask = advantages < 0
    mean_row_logp = (token_logps.detach() * mask).sum(dim=1) / row_counts
    pos_lp = float(mean_row_logp[pos_mask].mean().item()) if bool(pos_mask.any()) else 0.0
    neg_lp = float(mean_row_logp[neg_mask].mean().item()) if bool(neg_mask.any()) else 0.0

    return GRPOLossOutput(
        loss=loss,
        pg_loss=pg_loss.detach(),
        kl_loss=kl_loss.detach(),
        active_fraction=float(non_degen.float().mean().item()),
        pos_logp_mean=pos_lp,
        neg_logp_mean=neg_lp,
    )
