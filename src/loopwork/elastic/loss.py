"""Fp32 token divergences and elastic-depth step loss (1-GPU EP1 and multi-GPU EP2/EP4 safe).

Multi-GPU Expert Parallelism (`EP > 1`) invariants enforced here:
  1. Collective symmetry: when `distill_alpha > 0`, the frozen teacher forward executes unconditionally on
     every rank even if a rank's local micro-batch happens to contain `n_tokens == 0` supervised tokens.
     Skipping a forward on one rank would deadlock `DeepEP` all-to-all dispatch on the looped MoE layers.
  2. Token-chunked fp32 KL: `token_divergence` processes at most `chunk_tokens` rows at a time so
     200k-vocab checkpoints (`Inkling-2-Mini`) never materialize multi-gigabyte `[N, V]` fp32 planes.
  3. `all_passes` mode (`elastic_deepsup`): on multi-GPU `EP4` where weights take ~13.5 GiB/GPU instead
     of 52.8 GiB, supervises all `k in cfg.passes` per step against a single `teacher_passes` forward.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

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


def _token_divergence_slice(
    s_chunk: torch.Tensor,
    t_chunk: torch.Tensor,
    *,
    kind: LossKind,
    temperature: float,
    jsd_beta: float,
) -> torch.Tensor:
    s = s_chunk.float() / temperature
    t = t_chunk.float().detach() / temperature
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


def token_divergence(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    kind: LossKind = "reverse_kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Per-token divergence `[N]` evaluated strictly in fp32 in bounded-VRAM token chunks.

    Each chunk is activation-checkpointed when it needs grad: otherwise autograd keeps every chunk's fp32
    `log_softmax`/`exp` planes alive until backward (~4 x N x V x 4 bytes, ~26 GB per pass at 8k x 200k vocab),
    and chunking would bound nothing. Backward recomputes the chunk from its bf16 slice; values are identical."""
    fn = functools.partial(_token_divergence_slice, kind=kind, temperature=temperature, jsd_beta=jsd_beta)
    n = student_logits.size(0)
    parts = [
        _maybe_checkpoint(
            fn, student_logits[start : start + chunk_tokens], teacher_logits[start : start + chunk_tokens]
        )
        for start in range(0, n, chunk_tokens)
    ]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _maybe_checkpoint(fn: Callable[..., torch.Tensor], *args: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and any(a.requires_grad for a in args):
        out = torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        assert isinstance(out, torch.Tensor)
        return out
    return fn(*args)


def _ce_sum_slice(s_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(s_chunk.float(), y_chunk, reduction="sum")


def chunked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, *, chunk_tokens: int = 512) -> torch.Tensor:
    """Mean token cross-entropy in fp32 without materializing (or saving for backward) a full [N, V] fp32 plane."""
    n = logits.size(0)
    total = sum(
        (
            _maybe_checkpoint(
                _ce_sum_slice, logits[start : start + chunk_tokens], targets[start : start + chunk_tokens]
            )
            for start in range(0, n, chunk_tokens)
        ),
        logits.new_zeros((), dtype=torch.float32),
    )
    return total / max(n, 1)


def elastic_step_loss(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    cfg: ElasticLoopConfig,
    student_k: int,
    *,
    attention_mask: torch.Tensor | None = None,
    extra_forward_kwargs: dict[str, Any] | None = None,
    teacher_cache: dict[str, Any] | None = None,
) -> ElasticLossBreakdown:
    """Compute elastic SFT + self-distillation loss (`sampled_k` or multi-GPU `all_passes` mode).

    `teacher_cache`: a dict shared by several calls on the same micro-batch (per-pass backward). The first call
    runs the frozen teacher and stores its rows under "rows"; later calls reuse them, so the teacher runs once."""
    fwd_kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        fwd_kwargs["attention_mask"] = attention_mask
    if extra_forward_kwargs:
        fwd_kwargs.update(extra_forward_kwargs)

    shift_labels = labels[:, 1:]
    mask = shift_labels != IGNORE_INDEX
    n_tokens = int(mask.sum().item())
    y_rows = shift_labels[mask]

    # Run teacher ONCE unconditionally when distill_alpha > 0 (preserves DeepEP collective symmetry across EP ranks!)
    t_rows: torch.Tensor | None = None
    if cfg.distill_alpha > 0.0 and teacher_cache is not None and "rows" in teacher_cache:
        t_rows = teacher_cache["rows"]
    elif cfg.distill_alpha > 0.0:
        with frozen_base_teacher(model, cfg.teacher_passes, disable_adapter=cfg.disable_adapter_for_teacher):
            teacher_logits = model(**fwd_kwargs).logits
        if n_tokens > 0:
            t_rows = teacher_logits[:, :-1, :][mask].detach()
        del teacher_logits
        if teacher_cache is not None:
            teacher_cache["rows"] = t_rows

    ks_to_run: tuple[int, ...] = cfg.passes if (cfg.step_mode == "all_passes" and model.training) else (student_k,)

    sft_terms: list[torch.Tensor] = []
    dist_terms: list[torch.Tensor] = []
    tot_terms: list[torch.Tensor] = []
    zero_anchor: torch.Tensor | None = None

    for k_cur in ks_to_run:
        with loop_passes(model, k_cur):
            student_logits = model(**fwd_kwargs).logits

        if n_tokens == 0:
            z = student_logits.sum() * 0.0
            zero_anchor = z if zero_anchor is None else (zero_anchor + z)
            continue

        s_rows = student_logits[:, :-1, :][mask]
        sft_k = chunked_cross_entropy(s_rows, y_rows, chunk_tokens=cfg.divergence_chunk_tokens)
        if cfg.distill_alpha > 0.0 and t_rows is not None:
            dist_k = token_divergence(
                s_rows,
                t_rows,
                kind=cfg.loss_kind,
                temperature=cfg.temperature,
                jsd_beta=cfg.jsd_beta,
                chunk_tokens=cfg.divergence_chunk_tokens,
            ).mean()
            tot_k = (1.0 - cfg.distill_alpha) * sft_k + cfg.distill_alpha * dist_k
        else:
            dist_k = sft_k.detach() * 0.0
            tot_k = sft_k

        sft_terms.append(sft_k.detach())
        dist_terms.append(dist_k.detach())
        tot_terms.append(tot_k)

    rep_k = ks_to_run[-1]
    if n_tokens == 0 or not tot_terms:
        assert zero_anchor is not None
        return ElasticLossBreakdown(
            zero_anchor, zero_anchor.detach(), zero_anchor.detach(), rep_k, cfg.teacher_passes, 0
        )

    total = torch.stack(tot_terms).mean()
    sft_mean = torch.stack(sft_terms).mean()
    dist_mean = torch.stack(dist_terms).mean()
    return ElasticLossBreakdown(total, sft_mean, dist_mean, rep_k, cfg.teacher_passes, n_tokens)
