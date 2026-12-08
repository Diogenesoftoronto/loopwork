"""Configuration for elastic loop-depth self-distillation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

LossKind = Literal["forward_kl", "reverse_kl", "jsd"]


@dataclass(slots=True, frozen=True)
class ElasticLoopConfig:
    """Hyperparameters for elastic-depth LoRA post-training.

    Control arm (dead-fish baseline): set `passes=(3,)` and `distill_alpha=0.0` (compute-matched
    fixed-k SFT) to test whether elastic sampling actually improves k=1,2 beyond standard SFT.
    """

    passes: tuple[int, ...] = (1, 2, 3, 4)
    weights: tuple[float, ...] | None = None  # uniform when None
    teacher_passes: int = 3
    disable_adapter_for_teacher: bool = True
    distill_alpha: float = 0.5  # total = (1 - alpha) * L_sft + alpha * L_distill
    temperature: float = 1.0
    loss_kind: LossKind = "reverse_kl"
    jsd_beta: float = 0.5
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.passes or any(k < 1 for k in self.passes):
            raise ValueError(f"passes must be non-empty positive ints, got {self.passes}")
        if self.teacher_passes < 1:
            raise ValueError(f"teacher_passes must be >= 1, got {self.teacher_passes}")
        if not (0.0 <= self.distill_alpha <= 1.0):
            raise ValueError(f"distill_alpha must be in [0, 1], got {self.distill_alpha}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.weights is not None and (
            len(self.weights) != len(self.passes) or any(w < 0 for w in self.weights) or sum(self.weights) <= 0
        ):
            raise ValueError(f"weights {self.weights} must match passes {self.passes} with positive sum")

    @property
    def probabilities(self) -> tuple[float, ...]:
        if self.weights is None:
            p = 1.0 / len(self.passes)
            return (p,) * len(self.passes)
        s = sum(self.weights)
        return tuple(w / s for w in self.weights)
