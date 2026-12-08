"""Looped Contrastive Language Models (E4) and decision-model teachers (SubQ Snap, Baseten).

Follows the dual-encoder architecture from contrastive-lm.notion.site: a shared backbone (frozen or
LoRA-adapted Inkling-2-Mini) plus lightweight state/action projection heads (~2-20M params) trained
with bidirectional InfoNCE and optional soft-probability distillation from decision-model teachers.
Loop passes on the state encoder act as tunable test-time compute over pre-embedded actions.
"""

from loopwork.clm.heads import (
    ContrastiveDecisionHead,
    DualEncoderConfig,
    bidirectional_infonce_loss,
    pool_hidden,
    soft_teacher_kl_loss,
)
from loopwork.clm.teachers import BasetenClient, DecisionResult, SubQSnapClient

__all__ = [
    "BasetenClient",
    "ContrastiveDecisionHead",
    "DecisionResult",
    "DualEncoderConfig",
    "SubQSnapClient",
    "bidirectional_infonce_loss",
    "pool_hidden",
    "soft_teacher_kl_loss",
]
