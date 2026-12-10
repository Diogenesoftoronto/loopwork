"""Calibrated rewards: proper scoring rules, so the best policy reports its true beliefs.

A reward is *proper* when its expectation is maximised by predicting the true probabilities. 0/1
correctness is not: it pays the same for 51% and 99% confidence, and pays nothing for honest doubt.
Every reward here is proper and lies in [0, 1] (1 = certain and right):

- `brier_reward(dist, gold)`        1 - (multiclass Brier score) / 2.
- `log_reward(dist, gold)`          1 + log(p_gold) / log(1 / floor), clipped to [0, 1].
- `expected_*_reward(dist, target)` the same scores in expectation over an exact target distribution
                                    (tabular, forecast, SAT marginals, probabilistic rules): same
                                    optimum, no sampling noise.
- `confidence_reward(correct, q)`   for a policy that states an answer and a confidence q (verbalised
                                    or read from its own probability): correct - (q - correct)^2.
                                    Proper in q for any fixed answer, and still rewards being right
                                    (the RLCR objective).
- `question_reward(q, prediction)`  dispatch on a generated `Question`, using its exact target when
                                    it has one.

Used by the auto-k depth router (`loopwork.clm.auto_k`, default `quality="proper"`), offline GRPO rows
(`loopwork.rl.halo_offline_grpo`, when candidates carry a confidence) and `loopwork data score`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from loopwork.data.schema import Question


def _norm(dist: Mapping[str, float]) -> dict[str, float]:
    s = sum(max(float(v), 0.0) for v in dist.values())
    n = len(dist)
    return {k: (max(float(v), 0.0) / s if s > 0 else 1.0 / n) for k, v in dist.items()}


def brier_reward(dist: Mapping[str, float], gold: str) -> float:
    p = _norm(dist)
    return 1.0 - 0.5 * sum((v - (1.0 if k == gold else 0.0)) ** 2 for k, v in p.items())


def log_reward(dist: Mapping[str, float], gold: str, floor: float = 1e-4) -> float:
    p = _norm(dist).get(gold, 0.0)
    return min(1.0, max(0.0, 1.0 + math.log(max(p, floor)) / math.log(1.0 / floor)))


def expected_brier_reward(dist: Mapping[str, float], target: Mapping[str, float]) -> float:
    """E_{y ~ target}[brier_reward(dist, y)] = 1 - (sum p^2 - 2 sum p t + 1) / 2, maximised at p = t."""
    p, t = _norm(dist), _norm(target)
    keys = set(p) | set(t)
    return 1.0 - 0.5 * (
        sum(p.get(k, 0.0) ** 2 for k in keys) - 2 * sum(p.get(k, 0.0) * t.get(k, 0.0) for k in keys) + 1.0
    )


def expected_log_reward(dist: Mapping[str, float], target: Mapping[str, float], floor: float = 1e-4) -> float:
    t = _norm(target)
    return sum(tv * log_reward(dist, k, floor) for k, tv in t.items() if tv > 0)


def confidence_reward(correct: float, confidence: float) -> float:
    """correct - (confidence - correct)^2: proper in the stated confidence; in [-1, 1]."""
    c, q = float(correct), min(max(float(confidence), 0.0), 1.0)
    return c - (q - c) ** 2


def question_reward(
    q: Question, prediction: Mapping[str, Any], *, rule: str = "brier", use_target: bool = True
) -> float:
    """Reward for a prediction row (`{"probs": {...}}` or `{"p": float}`) on one generated question."""
    if q.type == "noul":
        p = min(max(float(prediction["p"]), 0.0), 1.0)
        dist = {"1": p, "0": 1.0 - p}
        gold = "1" if float(q.answer) >= 0.5 else "0"
        target = {"1": float(q.target), "0": 1.0 - float(q.target)} if q.target is not None else None  # ty: ignore[invalid-argument-type]
    else:
        dist = {str(k): float(v) for k, v in prediction["probs"].items()}
        if isinstance(q.criteria, dict):
            dist = {k: dist.get(k, 0.0) for k in q.criteria}
        gold = str(q.answer)
        target = dict(q.target) if isinstance(q.target, Mapping) else None
    if use_target and target is not None:
        return expected_brier_reward(dist, target) if rule == "brier" else expected_log_reward(dist, target)
    return brier_reward(dist, gold) if rule == "brier" else log_reward(dist, gold)
