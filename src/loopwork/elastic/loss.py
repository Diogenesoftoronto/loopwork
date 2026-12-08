"""Fp32 token divergences and elastic-depth step loss (aligned with Halo's `divergences.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from loopwork.elastic.config import ElasticLoopConfig, LossKind
from loopwork.elastic.sampler import frozen_base_teacher, loop_passes

IGNORE_INDEX = -100


@dataclass(slots=True, frozen=True)
class ElasticLossBreakdown:
    total: torch.Tensor
    sft: torch.Tensor
    distill: torch.Tensor
    student_k: int
    teacher_k: int
    n_tokens: int


def token_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    kind: LossKind = "reverse_kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
) -> torch.Tensor:
    """Per-token divergence `[N]` evaluated strictly in fp32 (bf16 `log p - log q` cancellation can
    flip signs) and scaled by `T^2` so gradients stay O(1) across temperatures."""
    s = student_logits.float() / temperature
    t = teacher_logits.float().detach() / temperature
    log_ps = F.log_softmax(s, dim=-1)
    log_pt = F.log_softmax(t, dim=-1)
    if kind == "forward_kl":
        div = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
    elif kind == "reverse_kl":
        div = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
    elif kind == "jsd":
        b = jsd_beta
        pm = b * log_pt.exp() + (1.0 - b) * log_ps.exp()
        log_pm = pm.clamp_min(1e-30).log()
        kl_t = (log_pt.exp() * (log_pt - log_pm)).sum(dim=-1)
        kl_s = (log_ps.exp() * (log_ps - log_pm)).sum(dim=-1)
        div = b * kl_t + (1.0 - b) * kl_s
    else:
        raise ValueError(f"Unknown divergence kind: {kind}")
    return div * (temperature * temperature)


def elastic_step_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    cfg: ElasticLoopConfig,
    student_k: int,
    *,
    attention_mask: torch.Tensor | None = None,
    extra_forward_kwargs: dict[str, Any] | None = None,
) -> ElasticLossBreakdown:
    """Compute `(1 - alpha) * L_sft(student_k) + alpha * L_distill(student_k, teacher_k)`.

    Uses only supervised positions (`labels[:, 1:] != -100`). When `distill_alpha == 0.0`, skips the
    teacher forward entirely (matching the compute-matched SFT control).
    """
    fwd_kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        fwd_kwargs["attention_mask"] = attention_mask
    if extra_forward_kwargs:
        fwd_kwargs.update(extra_forward_kwargs)

    with loop_passes(model, student_k):
        student_logits = model(**fwd_kwargs).logits

    shift_student = student_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != IGNORE_INDEX
    n_tokens = int(mask.sum().item())

    if n_tokens == 0:
        zero = student_logits.sum() * 0.0
        return ElasticLossBreakdown(zero, zero, zero, student_k, cfg.teacher_passes, 0)

    s_rows = shift_student[mask]
    y_rows = shift_labels[mask]
    sft = F.cross_entropy(s_rows.float(), y_rows)

    if cfg.distill_alpha > 0.0:
        with frozen_base_teacher(model, cfg.teacher_passes, disable_adapter=cfg.disable_adapter_for_teacher):
            teacher_logits = model(**fwd_kwargs).logits
        t_rows = teacher_logits[:, :-1, :][mask]
        distill = token_divergence(
            s_rows, t_rows, kind=cfg.loss_kind, temperature=cfg.temperature, jsd_beta=cfg.jsd_beta
        ).mean()
        total = (1.0 - cfg.distill_alpha) * sft + cfg.distill_alpha * distill
    else:
        distill = sft.detach() * 0.0
        total = sft

    return ElasticLossBreakdown(total, sft.detach(), distill.detach(), student_k, cfg.teacher_passes, n_tokens)
