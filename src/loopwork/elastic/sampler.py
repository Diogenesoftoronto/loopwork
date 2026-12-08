"""Deterministic pass-count scheduling and safe context managers for looped models."""

from __future__ import annotations

import random
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from typing import Any

import torch

from loopwork.elastic.config import ElasticLoopConfig


def _iter_loop_configs(model: Any) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    for mod in [model, *model.modules()]:
        cfg = getattr(mod, "config", None)
        for cand in (cfg, getattr(cfg, "text_config", None) if cfg is not None else None):
            if cand is not None and id(cand) not in seen and hasattr(cand, "loop_num_passes"):
                seen.add(id(cand))
                out.append(cand)
    return out


@contextmanager
def loop_passes(model: Any, k: int) -> Generator[int]:
    """Temporarily set `loop_num_passes = k` on every looped config in `model`, restoring on exit.

    Raises `ValueError` if `model` has no `loop_num_passes` config (fail loud rather than silently
    training a fixed-depth model while claiming elastic depth).
    """
    cfgs = _iter_loop_configs(model)
    if not cfgs:
        raise ValueError(f"{type(model).__name__} exposes no `loop_num_passes` config")
    saved = [int(c.loop_num_passes) for c in cfgs]
    for c in cfgs:
        c.loop_num_passes = k
    try:
        yield len(cfgs)
    finally:
        for c, prev in zip(cfgs, saved, strict=True):
            c.loop_num_passes = prev


@contextmanager
def frozen_base_teacher(model: torch.nn.Module, k: int, *, disable_adapter: bool = True) -> Generator[None]:
    """Run `model` as a frozen teacher at `k` passes without copying weights.

    Puts the model in `eval()` + `torch.no_grad()`, sets `loop_num_passes = k`, and disables PEFT
    adapters when `disable_adapter=True` and the model exposes `disable_adapter()`.
    """
    was_training = model.training
    disable_fn = getattr(model, "disable_adapter", None)
    adapter_ctx = disable_fn() if (disable_adapter and callable(disable_fn)) else nullcontext()
    model.eval()
    try:
        with torch.no_grad(), adapter_ctx, loop_passes(model, k):
            yield
    finally:
        if was_training:
            model.train()


class PassSchedule:
    """Step-indexed sampler for student loop count `k`.

    Pure function of `(seed, step, micro_step)` so every distributed rank picks the exact same `k`
    at every micro-batch without an extra NCCL broadcast.
    """

    def __init__(self, cfg: ElasticLoopConfig) -> None:
        self.cfg = cfg
        self._probs = cfg.probabilities

    def sample(self, step: int, micro_step: int = 0) -> int:
        if len(self.cfg.passes) == 1:
            return self.cfg.passes[0]
        rng = random.Random(f"elastic:{self.cfg.seed}:{step}:{micro_step}")
        return rng.choices(self.cfg.passes, weights=self._probs, k=1)[0]
