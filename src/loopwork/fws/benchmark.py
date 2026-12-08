"""Head-to-head E3 projection sampler benchmark (Vanilla MH vs Surprise-MH vs KL-Gated SMC)."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from loopwork.fws.config import ProjectionConfig, SMCConfig
from loopwork.fws.sampler import project_surprise_mh, project_trace
from loopwork.fws.smc import project_smc


@dataclass(slots=True, frozen=True)
class SamplerBenchRow:
    method: str
    budget_label: str
    tv_distance: float
    mean_forwards: float
    mean_layer_calls: float
    valid_rate: float
    wall_ms_per_sample: float
    tv_ci_lo: float = float("nan")
    tv_ci_hi: float = float("nan")


def _tv(exact: dict[tuple[int, ...], float], counts: Counter[tuple[int, ...]], n: int) -> float:
    return 0.5 * sum(abs(exact.get(k, 0.0) - counts[k] / n) for k in set(exact) | set(counts))


def _tv_bootstrap_ci(
    exact: dict[tuple[int, ...], float], counts: Counter[tuple[int, ...]], n: int, *, iters: int = 400, seed: int = 0
) -> tuple[float, float]:
    """95% CI for the empirical TV by multinomial resampling of the n draws."""
    keys = sorted(set(exact) | set(counts))
    p_hat = np.array([counts[k] / n for k in keys])
    target = np.array([exact.get(k, 0.0) for k in keys])
    rng = np.random.default_rng(seed)
    tvs = 0.5 * np.abs(rng.multinomial(n, p_hat, size=iters) / n - target).sum(axis=1)
    lo, hi = np.quantile(tvs, [0.025, 0.975])
    return float(lo), float(hi)


def benchmark_exact_posterior(
    model: Any,
    exact_dist: dict[tuple[int, ...], float],
    *,
    verifier: Callable[[str], bool] | None,
    beta: float = 1.2,
    temperature: float = 1.2,
    n_samples: int = 800,
) -> list[SamplerBenchRow]:
    """Compare empirical Total Variation distance & forward-pass cost against an exact posterior."""
    length = len(next(iter(exact_dist.keys())))
    rows: list[SamplerBenchRow] = []

    def measure(method: str, label: str, draw: Callable[[int], Any]) -> None:
        counts: Counter[tuple[int, ...]] = Counter()
        fwds = calls = valids = 0
        t0 = time.perf_counter()
        for s in range(n_samples):
            r = draw(s)
            counts[r.token_ids] += 1
            fwds += r.stats.forward_passes
            calls += r.stats.layer_call_units
            valids += int(r.stats.info_preserved is not False)
        ms = (time.perf_counter() - t0) * 1000 / n_samples
        lo, hi = _tv_bootstrap_ci(exact_dist, counts, n_samples)
        rows.append(
            SamplerBenchRow(
                method,
                label,
                _tv(exact_dist, counts, n_samples),
                fwds / n_samples,
                calls / n_samples,
                valids / n_samples,
                ms,
                lo,
                hi,
            )
        )

    def mh_cfg(nm: int, seed: int, *, surprise_eta: float = 0.0, proposal_gamma: float = 1.0) -> ProjectionConfig:
        return ProjectionConfig(
            block_size=length,
            max_tokens=length,
            n_mcmc=nm,
            temperature=temperature,
            beta=beta,
            enforce_verifier_in_chain=(verifier is not None),
            seed=seed,
            surprise_eta=surprise_eta,
            proposal_gamma=proposal_gamma,
        )

    # 1. Vanilla uniform MH across N_mcmc budgets
    for nm in (2, 6, 16, 40):
        measure(
            "uniform_mh",
            f"N={nm}",
            lambda s, nm=nm: project_trace(
                model, query="q", expert_trajectory="e", cfg=mh_cfg(nm, 1000 + s), verifier=verifier
            ),
        )

    # 2. Surprise-PoE MH across N_mcmc budgets
    for nm in (2, 6, 16, 40):
        measure(
            "surprise_poe_mh",
            f"N={nm}",
            lambda s, nm=nm: project_surprise_mh(
                model,
                query="q",
                expert_trajectory="e",
                cfg=mh_cfg(nm, 2000 + s, surprise_eta=1.2, proposal_gamma=0.45),
                verifier=verifier,
            ),
        )

    # 3. Entropy-gated product-of-experts SMC across particle counts K
    for kp in (4, 8, 16, 32):
        measure(
            "entropy_gated_smc",
            f"K={kp}",
            lambda s, kp=kp: project_smc(
                model,
                query="q",
                expert_trajectory="e",
                cfg=SMCConfig(
                    n_particles=kp,
                    max_tokens=length,
                    resample_every=2,
                    temperature=temperature,
                    beta=beta,
                    gamma_min=0.05,
                    gamma_max=0.85,
                    kl_gate_alpha=4.0,
                    kl_gate_delta=0.35,
                    seed=3000 + s,
                ),
                verifier=verifier,
            ),
        )

    return rows
