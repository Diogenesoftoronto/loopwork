"""Small, dependency-light statistics used across experiments (numpy only)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class CI(NamedTuple):
    mean: float
    lo: float
    hi: float


def bootstrap_ci(values: Sequence[float] | np.ndarray, *, iters: int = 2000, level: float = 0.95, seed: int = 0) -> CI:
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return CI(float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(iters, v.size))].mean(axis=1)
    a = (1 - level) / 2 * 100
    return CI(float(v.mean()), float(np.percentile(means, a)), float(np.percentile(means, 100 - a)))


def paired_bootstrap_diff(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray, *, iters: int = 2000, seed: int = 0
) -> CI:
    """CI of mean(a - b) over the same items (e.g. accuracy at k=2 vs k=3 on identical questions).
    Pairing removes item difficulty from the noise, so it is the right test for loop-count effects."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(d, iters=iters, seed=seed)


def overlaps(x: CI, y: CI) -> bool:
    return not (x.hi < y.lo or y.hi < x.lo)
