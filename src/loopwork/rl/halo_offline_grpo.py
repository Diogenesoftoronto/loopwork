"""Halo 1.3.0 `OfflineGRPOTrainer` bridge for 1-GPU Inkling-2-Mini LoRA RL (`E5`).

Why Offline / Iterative Loop-GRPO is the ideal cheap RL strategy on Inkling-2-Mini:
  1. Halo 1.3.0 refuses Online / Environmental GRPO adapter-sync on `inkling2_loop` (`inkling2.md` §Inkling-2-Mini),
     and standard PPO requires a second 53 GB critic model.
  2. `OfflineGRPOTrainer` (`halo launch grpo/offline`) runs on ONE H200 (`EP1`) with PEFT attention LoRA (`r=16`),
     `use_chunked_grpo_logprobs: true` (never materializing `[B, T, 201024]` full-vocab logits), and scores the
     Schulman k3 KL reference live by toggling `disable_adapter()` (0 GB extra VRAM, ~2.5 H200-hours total).
  3. Supports Halo's native `whitecircle` + `accuracy` reward terms via `halo run score-offline-grpo`.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from loopwork.elastic.sampler import loop_passes
from loopwork.rl.grpo import compute_loop_reward


@dataclass(slots=True, frozen=True)
class OfflineRolloutCandidate:
    completion: str
    passes: int
    task_correct: float
    wc_verdict: float | None = None
    #: stated confidence that the answer is right (verbalised, or the policy's own probability). When
    #: every candidate has one, the task term becomes the proper `confidence_reward` (RLCR).
    confidence: float | None = None


def format_halo_offline_grpo_row(
    user_prompt: str,
    candidates: list[OfflineRolloutCandidate],
    *,
    loop_cost_penalty: float = 0.03,
    wc_weight: float = 0.5,
) -> dict[str, Any]:
    """Build one conversational group row matching Halo `OfflineGRPOTrainer`'s dataset schema."""
    if len(candidates) < 2:
        raise ValueError("Offline GRPO requires at least 2 completions per prompt group")

    if all(c.confidence is not None for c in candidates):
        from loopwork.data.rewards import confidence_reward

        scores = [confidence_reward(c.task_correct, float(c.confidence or 0.0)) for c in candidates]
    else:
        scores = [c.task_correct for c in candidates]
    tc = torch.tensor(scores, dtype=torch.float32)
    ks = torch.tensor([c.passes for c in candidates], dtype=torch.float32)
    has_wc = all(c.wc_verdict is not None for c in candidates)
    wc = torch.tensor([float(c.wc_verdict or 0.0) for c in candidates], dtype=torch.float32) if has_wc else None
    rewards = compute_loop_reward(
        tc, ks, loop_cost_penalty=loop_cost_penalty, wc_verdict=wc, wc_weight=wc_weight
    ).tolist()

    return {
        "prompt": [{"role": "user", "content": user_prompt}],
        "completions": [[{"role": "assistant", "content": c.completion}] for c in candidates],
        "rewards": [round(float(r), 6) for r in rewards],
        "loop_passes": [int(c.passes) for c in candidates],
    }


def write_halo_offline_grpo_jsonl(rows: Iterable[dict[str, Any]], out_path: Path) -> int:
    """Write validated Offline-GRPO group rows to JSONL. Returns row count."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            comps = row.get("completions", [])
            rews = row.get("rewards", [])
            if len(comps) != len(rews) or len(comps) < 2:
                raise ValueError(f"Invalid group row at index {count}: completions/rewards mismatch")
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_loop_offline_grpo_trainer_cls(default_passes: int = 3) -> type[Any]:
    """Return a subclass of Halo's `OfflineGRPOTrainer` that Cycles loop depth `k` across micro-steps."""
    mod = importlib.import_module("halo.trainers.grpo.offline.trainer")
    base_cls: type[Any] = mod.OfflineGRPOTrainer

    class LoopAwareOfflineGRPOTrainer(base_cls):
        """Executes Offline GRPO updates across elastic loop depths `k in passes_schedule`."""

        def __init__(
            self,
            *args: Any,
            passes_schedule: tuple[int, ...] = (1, 2, 3, 4),
            **kwargs: Any,
        ) -> None:
            self._passes_schedule = passes_schedule or (default_passes,)
            self._loop_step_idx = 0
            super().__init__(*args, **kwargs)

        def compute_loss(self, model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            k = (
                self._passes_schedule[self._loop_step_idx % len(self._passes_schedule)]
                if model.training
                else default_passes
            )
            if model.training:
                self._loop_step_idx += 1
            with loop_passes(model, k):
                return super().compute_loss(model, inputs, *args, **kwargs)

    return LoopAwareOfflineGRPOTrainer
