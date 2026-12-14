"""Fit a one-split movement policy from previously measured Inkling decisions.

The tree chooses a single feature threshold and the majority action on each
side. Mirror left and right, as a direction relative to the target, to pool the
two sides. No waypoint labels, returns, success bits or synthetic actions.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).resolve().parents[1] / "paper/serving"
NAMES = ("forward", "toward", "away", "backward")


def relative(move: int, bearing: float) -> int:
    if move in (1, 2) and bearing < 0:
        return 3 - move
    return move


def moves(arm: str, passes: int):
    for game in ("doom", "quake"):
        with gzip.open(ARCHIVE / f"{game}-{arm}.json.gz", "rt") as f:
            trace = json.load(f)
        for trial in trace["rows"]:
            if trial["policy"] != passes:
                continue
            x, y, yaw = trial["initial"][:3]
            gx, gy = trial["goal"]
            for step in trial["steps"]:
                current = dict(zip(trace["step_columns"], step, strict=True))
                bearing = (math.degrees(math.atan2(gy - y, gx - x)) - yaw + 180) % 360 - 180
                yield (trial["seed"], abs(round(bearing)), relative(current["request"], bearing))
                x, y, yaw = current["x"], current["y"], current["yaw"]


def fit(arm: str, passes: int = 2):
    rows = np.array(list(moves(arm, passes)), dtype=int)
    train = rows[:, 0] != 44
    _, angles, labels = rows[train].T
    counts = np.zeros((181, 4), dtype=int)
    np.add.at(counts, (angles, labels), 1)
    lower = counts.cumsum(axis=0)[:-1]
    higher = counts.sum(axis=0) - lower
    idx = int(np.argmax(lower.max(axis=1) + higher.max(axis=1)))
    actions = [int(lower[idx].argmax()), int(higher[idx].argmax())]
    predicted = np.where(rows[:, 1] <= idx, *actions)
    return dict(
        arm=arm,
        passes=passes,
        threshold=idx,
        actions=actions,
        n_train=int(train.sum()),
        train_hits=int(sum(predicted[train] == rows[train, 2])),
        n_test=int((~train).sum()),
        test_hits=int(sum(predicted[~train] == rows[~train, 2])),
    )


def predict(model: dict, obs: dict) -> int:
    bearing = obs["bearing"]
    move = model["actions"][int(abs(round(bearing)) > model["threshold"])]
    return relative(move, bearing)


def policy(arm: str, passes: int = 2):
    model = fit(arm, passes)
    return lambda obs: predict(model, obs)


if __name__ == "__main__":
    print(json.dumps([fit(a, k) for a in ("base", "elastic", "decision") for k in (2, 3)], indent=2))
