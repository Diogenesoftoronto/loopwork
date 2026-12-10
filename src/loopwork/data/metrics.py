"""Score any decision model's probabilities on generated examples: accuracy and calibration.

Predictions are JSONL rows `{"id": <example id>, "q": <question id>, "probs": {key: p}}` for choice
questions and `{"id", "q", "p": <probability of yes>}` for noul questions, so any model (our heads
at each loop depth, a hosted decision API as a comparison) can be scored the same way.

Per task and family: accuracy, Brier score, log loss, expected calibration error (10 bins on the
top probability), and, where the example carries an exact `target`, the oracle's Brier score on the
same items (the floor no model can beat) so the calibration gap is visible directly.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from loopwork.data.schema import DecisionExample, Question


def _as_dist(q: Question, pred: Mapping[str, Any]) -> dict[str, float]:
    if q.type == "noul":
        p = min(max(float(pred["p"]), 0.0), 1.0)
        return {"1": p, "0": 1.0 - p}
    probs = {str(k): max(float(v), 0.0) for k, v in pred["probs"].items()}
    keys = list(q.criteria) if isinstance(q.criteria, dict) else list(probs)
    s = sum(probs.get(k, 0.0) for k in keys)
    return {k: (probs.get(k, 0.0) / s if s > 0 else 1.0 / len(keys)) for k in keys}


def _gold(q: Question) -> str:
    return ("1" if float(q.answer) >= 0.5 else "0") if q.type == "noul" else str(q.answer)


def _oracle(q: Question) -> dict[str, float] | None:
    if q.target is None:
        return None
    if q.type == "noul":
        t = float(q.target)  # ty: ignore[invalid-argument-type]
        return {"1": t, "0": 1.0 - t}
    return {str(k): float(v) for k, v in q.target.items()} if isinstance(q.target, Mapping) else None


def _brier(dist: Mapping[str, float], gold: str) -> float:
    return sum((p - (1.0 if k == gold else 0.0)) ** 2 for k, p in dist.items())


def _ece(rows: list[tuple[float, bool]], bins: int = 10) -> float:
    if not rows:
        return float("nan")
    buckets: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for conf, hit in rows:
        buckets[min(int(conf * bins), bins - 1)].append((conf, hit))
    return sum(
        len(b) / len(rows) * abs(sum(c for c, _ in b) / len(b) - sum(h for _, h in b) / len(b))
        for b in buckets.values()
    )


def score(
    examples: Iterable[DecisionExample],
    predictions: Iterable[Mapping[str, Any]],
    *,
    by_meta: tuple[str, ...] = ("step",),
) -> dict[str, dict[str, float]]:
    """Metrics per slice. `reward` is the calibrated (proper, expected-under-target) Brier reward of
    `loopwork.data.rewards`; `by_meta` adds slices such as `step:<n>` for growing-state tasks."""
    from loopwork.data.rewards import question_reward

    preds = {(str(p["id"]), str(p["q"])): p for p in predictions}
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    conf: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for ex in examples:
        for q in ex.questions:
            pred = preds.get((ex.id, q.id))
            if pred is None:
                continue
            dist, gold = _as_dist(q, pred), _gold(q)
            top = max(dist, key=lambda k: dist[k])
            hit = top == gold
            slices = ["all", f"family:{ex.family}", f"task:{ex.task}", f"difficulty:{ex.difficulty}"]
            slices += [f"{m}:{ex.meta[m]}" for m in by_meta if m in ex.meta]
            reward = question_reward(q, pred)
            for key in slices:
                m = acc[key]
                m["accuracy"].append(float(hit))
                m["reward"].append(reward)
                m["brier"].append(_brier(dist, gold))
                m["log_loss"].append(-math.log(max(dist.get(gold, 0.0), 1e-12)))
                if (o := _oracle(q)) is not None:
                    m["oracle_brier"].append(_brier(o, gold))
                    m["model_brier_on_oracle_items"].append(_brier(dist, gold))
                conf[key].append((dist[top], hit))
    out: dict[str, dict[str, float]] = {}

    def order(key: str) -> tuple[str, int, str]:
        head, _, tail = key.partition(":")
        return (head, int(tail) if tail.isdigit() else -1, tail)

    for key in sorted(acc, key=order):
        m = acc[key]
        row = {name: sum(v) / len(v) for name, v in m.items() if v}
        row["n"] = float(len(m["accuracy"]))
        row["ece"] = _ece(conf[key])
        out[key] = row
    return out


def baseline_predictions(examples: Iterable[DecisionExample], kind: str) -> list[dict[str, Any]]:
    """`uniform` (chance) or `oracle` (exact target where known, else the answer): the scorer's
    reference points."""
    rows = []
    for ex in examples:
        for q in ex.questions:
            if q.type == "noul":
                p = 0.5 if kind == "uniform" else float(q.target if q.target is not None else q.answer)  # ty: ignore[invalid-argument-type]
                rows.append({"id": ex.id, "q": q.id, "p": p})
            elif isinstance(q.criteria, dict):
                keys = list(q.criteria)
                if kind == "uniform":
                    probs = {k: 1.0 / len(keys) for k in keys}
                elif isinstance(q.target, Mapping):
                    probs = dict(q.target)
                else:
                    probs = {k: float(k == q.answer) for k in keys}
                rows.append({"id": ex.id, "q": q.id, "probs": probs})
    return rows
