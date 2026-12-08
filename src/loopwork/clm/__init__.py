"""Looped Contrastive Language Models (E4) and `/v1/systemone` decision-model teachers.

Follows the dual-encoder architecture from contrastive-lm.notion.site: a shared backbone (frozen or
LoRA-adapted Inkling-2-Mini) plus lightweight state/action projection heads (~2-20M params) trained
with bidirectional InfoNCE and optional soft-probability distillation from decision-model teachers
(SubQ Snap, TypeSafe Jev, and Baseten SystemOne decision models).
"""

from loopwork.clm.heads import (
    ContrastiveDecisionHead,
    DualEncoderConfig,
    bidirectional_infonce_loss,
    pool_hidden,
    soft_teacher_kl_loss,
)
from loopwork.clm.teachers import (
    BASETEN_DECISION_MODELS,
    BasetenClient,
    BasetenSystemOneClient,
    DecisionResult,
    SubQSnapClient,
    SystemOneBatchResult,
    SystemOneClient,
    TypeSafeJevClient,
)

__all__ = [
    "BASETEN_DECISION_MODELS",
    "BasetenClient",
    "BasetenSystemOneClient",
    "ContrastiveDecisionHead",
    "DecisionResult",
    "DualEncoderConfig",
    "SubQSnapClient",
    "SystemOneBatchResult",
    "SystemOneClient",
    "TypeSafeJevClient",
    "bidirectional_infonce_loss",
    "pool_hidden",
    "soft_teacher_kl_loss",
]
