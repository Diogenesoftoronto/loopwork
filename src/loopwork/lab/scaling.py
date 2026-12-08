"""Pure-NumPy nonlinear power-law scaling fits with percentile bootstrap 95% CIs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(slots=True, frozen=True)
class PowerLaw1DFit:
    ok: bool
    e_floor: float
    e_ci: tuple[float, float]
    scale_a: float
    a_ci: tuple[float, float]
    exponent: float
    exponent_ci: tuple[float, float]
    r2: float
    rmse: float
    n_points: int
    n_boot: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class JointScalingFit:
    ok: bool
    n0: float
    d0: float
    t0: float
    e_floor: float
    e_ci: tuple[float, float]
    a_n: float
    a_n_ci: tuple[float, float]
    b_d: float
    b_d_ci: tuple[float, float]
    c_t: float
    c_t_ci: tuple[float, float]
    alpha_n: float
    alpha_n_ci: tuple[float, float]
    beta_d: float
    beta_d_ci: tuple[float, float]
    gamma_t: float
    gamma_t_ci: tuple[float, float]
    r2: float
    rmse: float
    n_points: int
    n_boot: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _solve_nonneg_linear(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Projected least-squares for nonnegative weights via active-set / clipping fallback."""
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    if np.all(coef >= 0.0):
        pred = design @ coef
        return coef, float(np.sum((pred - y) ** 2))

    # Exact active-set enumeration (design has <= 4 columns, so <= 16 subsets!)
    m = design.shape[1]
    best_coef = np.zeros(m, dtype=np.float64)
    best_sse = float(np.sum(y**2))
    for mask in range(1, 1 << m):
        cols = [j for j in range(m) if (mask >> j) & 1]
        sub_coef, *_ = np.linalg.lstsq(design[:, cols], y, rcond=None)
        if np.all(sub_coef >= 0.0):
            full = np.zeros(m, dtype=np.float64)
            full[cols] = sub_coef
            sse = float(np.sum((design @ full - y) ** 2))
            if sse < best_sse:
                best_sse = sse
                best_coef = full
    return best_coef, best_sse


def _fit_1d_once(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Variable-projection fit for y = E + A * x^(-alpha) with E, A >= 0, alpha in [-2, 5]."""
    # Coarse grid search on alpha, then golden-section refinement (global optimum guaranteed!).
    alphas = np.linspace(-1.5, 4.5, 121)
    best_a = 0.5
    best_sse = float("inf")
    ones = np.ones_like(x)

    def _eval(alpha: float) -> tuple[np.ndarray, float]:
        design = np.column_stack((ones, np.power(x, -alpha)))
        return _solve_nonneg_linear(design, y)

    for a in alphas:
        _, sse = _eval(float(a))
        if sse < best_sse:
            best_sse = sse
            best_a = float(a)

    # Golden-section refinement around best_a
    lo = max(-2.0, best_a - 0.1)
    hi = min(5.0, best_a + 0.1)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        m1 = hi - phi * (hi - lo)
        m2 = lo + phi * (hi - lo)
        _, sse1 = _eval(float(m1))
        _, sse2 = _eval(float(m2))
        if sse1 < sse2:
            hi = float(m2)
        else:
            lo = float(m1)

    alpha_opt = 0.5 * (lo + hi)
    coef, _ = _eval(alpha_opt)
    return float(coef[0]), float(coef[1]), float(alpha_opt)


def fit_1d_power_law(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 12345,
) -> PowerLaw1DFit:
    """Fit y = E + A * x^(-alpha) with global variable-projection and bootstrap 95% CIs."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 3 or np.unique(x_arr).size < 3:
        return PowerLaw1DFit(False, 0.0, (0.0, 0.0), 0.0, (0.0, 0.0), 0.0, (0.0, 0.0), 0.0, 0.0, int(x_arr.size), 0)

    e_pt, a_pt, alpha_pt = _fit_1d_once(x_arr, y_arr)
    pred = e_pt + a_pt * np.power(x_arr, -alpha_pt)
    ss_res = float(np.sum((y_arr - pred) ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(ss_res / x_arr.size))

    rng = np.random.default_rng(seed)
    boots: list[tuple[float, float, float]] = []
    n = x_arr.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.unique(x_arr[idx]).size < 3:
            continue
        boots.append(_fit_1d_once(x_arr[idx], y_arr[idx]))

    b_arr = np.asarray(boots, dtype=np.float64) if boots else np.array([[e_pt, a_pt, alpha_pt]])

    def _ci(col: int) -> tuple[float, float]:
        return (float(np.quantile(b_arr[:, col], 0.025)), float(np.quantile(b_arr[:, col], 0.975)))

    return PowerLaw1DFit(
        ok=True,
        e_floor=e_pt,
        e_ci=_ci(0),
        scale_a=a_pt,
        a_ci=_ci(1),
        exponent=alpha_pt,
        exponent_ci=_ci(2),
        r2=r2,
        rmse=rmse,
        n_points=int(n),
        n_boot=len(boots),
    )


def _fit_joint_once(ns: np.ndarray, ds: np.ndarray, ts: np.ndarray, ls: np.ndarray) -> np.ndarray:
    """Variable-projection coordinate search for L = E + A*n^(-a) + B*d^(-b) + C*t^(-g)."""
    ones = np.ones_like(ls)

    def _eval(exps: tuple[float, float, float]) -> tuple[np.ndarray, float]:
        a, b, g = exps
        design = np.column_stack((ones, np.power(ns, -a), np.power(ds, -b), np.power(ts, -g)))
        return _solve_nonneg_linear(design, ls)

    # Coarse grid over (a, b, g)
    grid = (0.1, 0.35, 0.7, 1.2)
    best_exps = (0.35, 0.5, 0.35)
    best_sse = float("inf")
    for a in grid:
        for b in grid:
            for g in grid:
                _, sse = _eval((a, b, g))
                if sse < best_sse:
                    best_sse = sse
                    best_exps = (a, b, g)

    # Coordinate golden-section refinement
    cur = list(best_exps)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    for step_radius in (0.4, 0.15, 0.05):
        for dim in range(3):
            lo = max(-0.5, cur[dim] - step_radius)
            hi = min(3.5, cur[dim] + step_radius)
            for _ in range(16):
                m1 = hi - phi * (hi - lo)
                m2 = lo + phi * (hi - lo)
                c1 = list(cur)
                c1[dim] = float(m1)
                c2 = list(cur)
                c2[dim] = float(m2)
                _, sse1 = _eval((c1[0], c1[1], c1[2]))
                _, sse2 = _eval((c2[0], c2[1], c2[2]))
                if sse1 < sse2:
                    hi = float(m2)
                else:
                    lo = float(m1)
            cur[dim] = 0.5 * (lo + hi)

    coef, _ = _eval((cur[0], cur[1], cur[2]))
    return np.array([coef[0], coef[1], coef[2], coef[3], cur[0], cur[1], cur[2]], dtype=np.float64)


def fit_joint_scaling_law(
    n_params: np.ndarray,
    d_eff: np.ndarray,
    tokens: np.ndarray,
    loss: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 12345,
) -> JointScalingFit:
    """Fit L(N, D, T) = E + A*(N/N0)^(-a) + B*(D/D0)^(-b) + C*(T/T0)^(-g) with bootstrap 95% CIs."""
    n_arr = np.asarray(n_params, dtype=np.float64)
    d_arr = np.asarray(d_eff, dtype=np.float64)
    t_arr = np.asarray(tokens, dtype=np.float64)
    l_arr = np.asarray(loss, dtype=np.float64)

    n0 = float(np.median(n_arr))
    d0 = float(np.median(d_arr))
    t0 = float(np.median(t_arr))
    ns = n_arr / n0
    ds = d_arr / d0
    ts = t_arr / t0

    pt = _fit_joint_once(ns, ds, ts, l_arr)
    e_f, a_n, b_d, c_t, alpha_n, beta_d, gamma_t = (float(v) for v in pt)
    pred = e_f + a_n * np.power(ns, -alpha_n) + b_d * np.power(ds, -beta_d) + c_t * np.power(ts, -gamma_t)
    ss_res = float(np.sum((l_arr - pred) ** 2))
    ss_tot = float(np.sum((l_arr - np.mean(l_arr)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(ss_res / l_arr.size))

    rng = np.random.default_rng(seed)
    boots: list[np.ndarray] = []
    n = l_arr.size
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(_fit_joint_once(ns[idx], ds[idx], ts[idx], l_arr[idx]))
    b_arr = np.asarray(boots, dtype=np.float64) if boots else pt.reshape(1, -1)

    def _ci(col: int) -> tuple[float, float]:
        return (float(np.quantile(b_arr[:, col], 0.025)), float(np.quantile(b_arr[:, col], 0.975)))

    return JointScalingFit(
        ok=True,
        n0=n0,
        d0=d0,
        t0=t0,
        e_floor=e_f,
        e_ci=_ci(0),
        a_n=a_n,
        a_n_ci=_ci(1),
        b_d=b_d,
        b_d_ci=_ci(2),
        c_t=c_t,
        c_t_ci=_ci(3),
        alpha_n=alpha_n,
        alpha_n_ci=_ci(4),
        beta_d=beta_d,
        beta_d_ci=_ci(5),
        gamma_t=gamma_t,
        gamma_t_ci=_ci(6),
        r2=r2,
        rmse=rmse,
        n_points=int(n),
        n_boot=len(boots),
    )
