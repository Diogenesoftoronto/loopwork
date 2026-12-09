"""Dual-encoder contrastive decision heads over a looped transformer backbone."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from loopwork.elastic.sampler import loop_passes

Pooling = Literal["last", "mean"]


@dataclass(slots=True, frozen=True)
class DualEncoderConfig:
    hidden_size: int
    embed_dim: int = 512
    mlp_hidden: int = 1024
    init_temperature: float = 0.07
    max_logit_scale: float = 100.0
    pooling: Pooling = "last"

    def __post_init__(self) -> None:
        if self.hidden_size < 1 or self.embed_dim < 1 or self.mlp_hidden < 1:
            raise ValueError("dimensions must be >= 1")
        if self.init_temperature <= 0.0 or self.max_logit_scale <= 0.0:
            raise ValueError("temperature and max_logit_scale must be > 0")


def _make_projector(in_dim: int, hid: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, hid),
        nn.GELU(),
        nn.Linear(hid, out_dim, bias=False),
    )


def pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor | None, mode: Pooling = "last") -> torch.Tensor:
    """Pool `[B, T, H]` -> `[B, H]` respecting right-padding when `attention_mask` is given."""
    if attention_mask is None:
        return hidden[:, -1, :] if mode == "last" else hidden.mean(dim=1)
    mask = attention_mask.to(dtype=hidden.dtype)
    if mode == "mean":
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (hidden * mask.unsqueeze(-1)).sum(dim=1) / denom
    # Last non-padded position per row.
    lengths = attention_mask.long().sum(dim=1).clamp_min(1) - 1
    rows = torch.arange(hidden.size(0), device=hidden.device)
    return hidden[rows, lengths]


def _extract_last_hidden(backbone: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """Call `backbone` (preferring its inner text/language_model trunk) and return `[B, T, H]`."""
    inner = getattr(backbone, "model", None)
    lm = getattr(inner, "language_model", None) if inner is not None else getattr(backbone, "language_model", None)
    if lm is not None and hasattr(lm, "layers"):
        target = lm
    elif inner is not None and hasattr(inner, "layers"):
        target = inner
    else:
        target = backbone
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if target is backbone:
        kwargs["output_hidden_states"] = True
    out = target(**kwargs)
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state
    if hasattr(out, "hidden_states") and out.hidden_states:
        return out.hidden_states[-1]
    raise RuntimeError(f"Could not extract hidden states from {type(backbone).__name__}")


class ContrastiveDecisionHead(nn.Module):
    """Lightweight state/action dual-encoder projection heads with typed decision interfaces."""

    def __init__(self, cfg: DualEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.state_proj = _make_projector(cfg.hidden_size, cfg.mlp_hidden, cfg.embed_dim)
        self.action_proj = _make_projector(cfg.hidden_size, cfg.mlp_hidden, cfg.embed_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg.init_temperature)))

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=self.cfg.max_logit_scale)

    def project_state(self, pooled: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.state_proj(pooled.float()), dim=-1)

    def project_action(self, pooled: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.action_proj(pooled.float()), dim=-1)

    def encode_states(
        self,
        backbone: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        passes: int | None = None,
        freeze_backbone: bool = False,
    ) -> torch.Tensor:
        """Encode states at optional loop depth `passes` -> L2-normalized `[B, D]`."""
        pass_ctx = loop_passes(backbone, passes) if passes is not None else nullcontext()
        grad_ctx = torch.no_grad() if freeze_backbone else nullcontext()
        with pass_ctx, grad_ctx:
            hidden = _extract_last_hidden(backbone, input_ids, attention_mask)
        pooled = pool_hidden(hidden, attention_mask, self.cfg.pooling)
        return self.project_state(pooled)

    def encode_actions(
        self,
        backbone: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        passes: int | None = None,
        freeze_backbone: bool = False,
    ) -> torch.Tensor:
        """Encode candidate actions (can be cached once across many state queries) -> `[C, D]`."""
        pass_ctx = loop_passes(backbone, passes) if passes is not None else nullcontext()
        grad_ctx = torch.no_grad() if freeze_backbone else nullcontext()
        with pass_ctx, grad_ctx:
            hidden = _extract_last_hidden(backbone, input_ids, attention_mask)
        pooled = pool_hidden(hidden, attention_mask, self.cfg.pooling)
        return self.project_action(pooled)

    def logits(self, state_embs: torch.Tensor, action_embs: torch.Tensor) -> torch.Tensor:
        """Scaled cosine similarity `[B, C]` (or `[B, B]` for in-batch pairs)."""
        return self.logit_scale * (state_embs @ action_embs.T)

    # --- typed CLM interfaces (contrastive-lm.notion.site) ----------------------------------------
    def choice(self, state_embs: torch.Tensor, candidate_action_embs: torch.Tensor) -> torch.Tensor:
        """Probability distribution `[B, C]` over discrete candidate actions."""
        return F.softmax(self.logits(state_embs, candidate_action_embs), dim=-1)

    def noul(self, state_embs: torch.Tensor, true_emb: torch.Tensor, false_emb: torch.Tensor) -> torch.Tensor:
        """Binary truth probability `[B]` in `(0, 1)` for a hypothesis against its negation."""
        pair = torch.stack([true_emb.squeeze(0), false_emb.squeeze(0)], dim=0)
        return self.choice(state_embs, pair)[:, 0]

    def score(
        self, state_embs: torch.Tensor, rubric_embs: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expected scalar rating `[B]` and level probabilities `[B, L]` along an ordered rubric."""
        probs = self.choice(state_embs, rubric_embs)
        expected = (probs * values.to(probs.dtype)).sum(dim=-1)
        return expected, probs


def bidirectional_infonce_loss(
    state_embs: torch.Tensor, action_embs: torch.Tensor, logit_scale: torch.Tensor
) -> torch.Tensor:
    """Symmetric state->action and action->state InfoNCE loss over a batch of `(state_i, action_i)`."""
    logits = logit_scale * (state_embs @ action_embs.T)
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def soft_teacher_kl_loss(student_logits: torch.Tensor, teacher_probs: torch.Tensor) -> torch.Tensor:
    """Forward KL `KL(p_teacher || p_student)` for distilling SubQ Snap / Baseten decision teachers."""
    p_t = teacher_probs.float().clamp_min(1e-12)
    p_t = p_t / p_t.sum(dim=-1, keepdim=True)
    log_ps = F.log_softmax(student_logits.float(), dim=-1)
    return (p_t * (p_t.log() - log_ps)).sum(dim=-1).mean()
