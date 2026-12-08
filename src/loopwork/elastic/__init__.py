"""Elastic loop-depth self-distillation (E2).

Trains a looped transformer (e.g. Inkling-2-Mini, layers 6-17 run `k` times) so a single set of
LoRA weights performs well across pass counts `k in passes` (e.g. 1..4), by distilling from the
frozen base model at its native pass count (`teacher_passes=3`) with ZERO extra model VRAM:
disabling the LoRA adapter in eval/no_grad mode recovers the exact frozen base teacher in place.
"""

from loopwork.elastic.config import ElasticLoopConfig, LossKind
from loopwork.elastic.loss import ElasticLossBreakdown, elastic_step_loss, token_divergence
from loopwork.elastic.sampler import PassSchedule, frozen_base_teacher, loop_passes

__all__ = [
    "ElasticLoopConfig",
    "ElasticLossBreakdown",
    "LossKind",
    "PassSchedule",
    "elastic_step_loss",
    "frozen_base_teacher",
    "loop_passes",
    "token_divergence",
]
