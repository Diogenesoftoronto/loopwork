"""Head-to-head E3 projection sampler benchmark (Vanilla MH vs Surprise-MH vs KL-Gated SMC)."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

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

    # 1. Vanilla Uniform MH across N_mcmc budgets
    for nm in (2, 6, 16, 40):
        counts: Counter[tuple[int, ...]] = Counter()
        fwds = 0
        calls = 0
        valids = 0
        t0 = time.perf_counter()
        for s in range(n_samples):
            cfg = ProjectionConfig(
                block_size=length,
                max_tokens=length,
                n_mcmc=nm,
                temperature=temperature,
                beta=beta,
                enforce_verifier_in_chain=(verifier is not None),
                seed=1000 + s,
            )
            r = project_trace(model, query="q", expert_trajectory="e", cfg=cfg, verifier=verifier)
            counts[r.token_ids] += 1
            fwds += r.stats.forward_passes
            calls += r.stats.layer_call_units
            valids += int(r.stats.info_preserved is not False)
        ms = (time.perf_counter() - t0) * 1000 / n_samples
        tv = 0.5 * sum(abs(exact_dist.get(k, 0.0) - counts[k] / n_samples) for k in set(exact_dist) | set(counts))
        rows.append(
            SamplerBenchRow("uniform_mh", f"N={nm}", tv, fwds / n_samples, calls / n_samples, valids / n_samples, ms)
        )

    # 2. Surprise-PoE MH across N_mcmc budgets
    for nm in (2, 6, 16, 40):
        counts = Counter()
        fwds = 0
        calls = 0
        valids = 0
        t0 = time.perf_counter()
        for s in range(n_samples):
            cfg = ProjectionConfig(
                block_size=length,
                max_tokens=length,
                n_mcmc=nm,
                temperature=temperature,
                beta=beta,
                surprise_eta=1.2,
                proposal_gamma=0.45,
                enforce_verifier_in_chain=(verifier is not None),
                seed=2000 + s,
            )
            r = project_surprise_mh(model, query="q", expert_trajectory="e", cfg=cfg, verifier=verifier)
            counts[r.token_ids] += 1
            fwds += r.stats.forward_passes
            calls += r.stats.layer_call_units
            valids += int(r.stats.info_preserved is not False)
        ms = (time.perf_counter() - t0) * 1000 / n_samples
        tv = 0.5 * sum(abs(exact_dist.get(k, 0.0) - counts[k] / n_samples) for k in set(exact_dist) | set(counts))
        rows.append(
            SamplerBenchRow(
                "surprise_poe_mh", f"N={nm}", tv, fwds / n_samples, calls / n_samples, valids / n_samples, ms
            )
        )

    # 3. Entropy-Gated Product-of-Experts SMC across particle counts K
    for kp in (4, 8, 16, 32):
        counts = Counter()
        fwds = 0
        calls = 0
        valids = 0
        t0 = time.perf_counter()
        for s in range(n_samples):
            cfg_s = SMCConfig(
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
            )
            rs = project_smc(model, query="q", expert_trajectory="e", cfg=cfg_s, verifier=verifier)
            counts[rs.token_ids] += 1
            fwds += rs.stats.forward_passes
            calls += rs.stats.layer_call_units
            valids += int(rs.stats.info_preserved is not False)
        ms = (time.perf_counter() - t0) * 1000 / n_samples
        tv = 0.5 * sum(abs(exact_dist.get(k, 0.0) - counts[k] / n_samples) for k in set(exact_dist) | set(counts))
        rows.append(
            SamplerBenchRow(
                "entropy_gated_smc", f"K={kp}", tv, fwds / n_samples, calls / n_samples, valids / n_samples, ms
            )
        )

    return rows
