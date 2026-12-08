"""E3: projection-sampler benchmark, as one reproducible run (`loopwork lab e3`).

Two parts, both written to one run directory:

1. Exact posterior (CPU, deterministic seeds): uniform MH, surprise-PoE MH and entropy-gated SMC
   against the closed-form 81-state constrained target of `MultiTokenShockModel`; reports total
   variation distance with a 95% multinomial-bootstrap CI and decoder-layer calls per sample.
2. Loop-speculative wall clock (GPU when available): vanilla MH vs SMC at k=3 vs SMC drafting at
   k=1 and scoring at k=3, on the random-weight tiny Inkling-2-Mini.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from loopwork.fws.benchmark import benchmark_exact_posterior
from loopwork.fws.config import ProjectionConfig, SMCConfig
from loopwork.fws.toy import MultiTokenShockModel
from loopwork.hosts import detect_host
from loopwork.schema import EvalRow, RunMeta, RunWriter, new_run_id


def _loop_bench(gpu_tokens: int, n_queries: int, device: str) -> dict[str, dict[str, float]]:
    import torch

    from loopwork.evals.tiny import CharTokenizer, tiny_mini
    from loopwork.fws.sampler import HFSequenceModel, project_trace
    from loopwork.fws.smc import project_smc

    model = HFSequenceModel(tiny_mini(passes=3).to(device), CharTokenizer())
    variants: dict[str, Any] = {
        "vanilla_mh_n4": lambda s: project_trace(
            model,
            query="2+2=",
            expert_trajectory="4",
            cfg=ProjectionConfig(block_size=8, max_tokens=gpu_tokens, n_mcmc=4, seed=s),
            verifier=lambda t: len(t) > 0,
        ),
        "smc_k8_full_k3": lambda s: project_smc(
            model,
            query="2+2=",
            expert_trajectory="4",
            cfg=SMCConfig(
                n_particles=8, max_tokens=gpu_tokens, resample_every=8, draft_passes=3, target_passes=3, seed=s
            ),
            verifier=lambda t: len(t) > 0,
        ),
        "smc_k8_spec_k1_to_k3": lambda s: project_smc(
            model,
            query="2+2=",
            expert_trajectory="4",
            cfg=SMCConfig(
                n_particles=8, max_tokens=gpu_tokens, resample_every=8, draft_passes=1, target_passes=3, seed=s
            ),
            verifier=lambda t: len(t) > 0,
        ),
    }
    out: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for name, run in variants.items():
            run(0)  # warm up kernels / allocator
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            stats = [run(100 + q).stats for q in range(n_queries)]
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            out[name] = {
                "ms_per_query": round((time.perf_counter() - t0) * 1000 / n_queries, 1),
                "seq_forwards": sum(s.forward_passes for s in stats) / n_queries,
                "seq_layer_calls": sum(s.layer_call_units for s in stats) / n_queries,
                "mean_base_logp": round(
                    sum(getattr(s, "selected_logp", getattr(s, "final_logp", 0.0)) for s in stats) / n_queries, 2
                ),
            }
    return out


def run_e3(runs_dir: Path = Path("runs"), *, n_samples: int = 1000, gpu_tokens: int = 32, n_queries: int = 3) -> str:
    """Run E3 and return the run id."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = RunMeta(
        new_run_id("e3-sampler-bench"),
        "E3",
        "eval",
        detect_host(),
        config={"n_samples_exact": n_samples, "gpu_tokens": gpu_tokens, "n_queries": n_queries, "device": device},
        tags=["fws-benchmark", "smc-vs-mh"],
        notes="E3 projection sampler benchmark: uniform MH vs surprise-PoE MH vs entropy-gated / loop-speculative SMC.",
    )
    toy = MultiTokenShockModel()
    exact = toy.exact_posterior(beta=1.2, constrained=True)
    with RunWriter(runs_dir, meta) as w:
        rows = benchmark_exact_posterior(
            toy, exact, verifier=lambda t: t.endswith(",0"), beta=1.2, temperature=1.2, n_samples=n_samples
        )
        loop = _loop_bench(gpu_tokens, n_queries, device)
        w.meta.config["gpu_bench"] = loop
        w.eval(
            "e3_sampler_pareto",
            [
                EvalRow(
                    task=r.method,
                    metric="tv_distance",
                    value=r.tv_distance,
                    ci_lo=r.tv_ci_lo,
                    ci_hi=r.tv_ci_hi,
                    n=n_samples,
                    layer_calls=round(r.mean_layer_calls),
                )
                for r in rows
            ],
            x="layer_calls",
        )
        w.artifact(
            "evals/sampler_benchmark_detail.json",
            {"exact_posterior": [asdict(r) for r in rows], "gpu_loop_bench": loop},
        )
        return meta.run_id
