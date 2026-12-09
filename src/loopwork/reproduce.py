"""Re-run every experiment from scratch: `loopwork reproduce` (or `just reproduce`).

Stages, in order:

    e0       tiny looped transformers: loop-scaling + scaling-law suites (3 seeds) and controls
    e3       projection-sampler benchmark (exact posterior + loop-speculative wall clock)
    e5       GRPO vs elastic self-distillation vs both (3 seeds)
    e6       /v1/systemone decision benchmark against every provider with credentials
    e7       zero-shot OOD games suite against the same providers
    figures  SVG figures + proposal PDF + Space assets, rebuilt from runs/

The GPU stages (e0, e3, e5) are plain PyTorch with no vendor-specific code: they run on whatever
`torch` finds locally (NVIDIA CUDA, AMD ROCm, or CPU), or `--on modal` ships them as one Modal job
on an NVIDIA H100 inside White Circle's Halo 1.3.0 image, the image the competition reruns in.
e6/e7 only call HTTP APIs (Baseten Model APIs, optionally a CLM-8B server) plus a
CPU-sized Loopwork model, so they run on the calling machine, e.g. a Baseten Sandbox.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

GPU_STAGES = ("e0", "e3", "e5")
API_STAGES = ("e6", "e7")
ALL_STAGES = (*GPU_STAGES, *API_STAGES, "figures")

#: Providers e6/e7 try; any without credentials is skipped (never replaced by a simulated twin).
BENCH_PROVIDERS = (
    "baseten-joey-2b",
    "baseten-elephant-9b",
    "baseten-mammoth-27b",
    "baseten-bison-31b",
    "baseten-groundhog-26b",
    "baseten-cot-120b",
    "clm-8b",
    "typesafe-jev",
    "subq-snap",
)
E6_LOOPWORK = ("loopwork-k1", "loopwork-k3", "loopwork-k4", "loopwork-auto")


@dataclass(slots=True, frozen=True)
class Scale:
    """Full scale reproduces the paper; `quick` is a minutes-long smoke of the same code paths."""

    seeds: tuple[int, ...] = (42, 43, 44)
    control_seeds: tuple[int, ...] = (42,)
    loop_steps: int = 3600
    scaling_steps: int = 3200
    control_steps: int = 2800
    e5_pretrain_steps: int = 3200
    e5_post_steps: int = 750
    e3_samples: int = 1000

    @classmethod
    def quick(cls) -> Scale:
        return cls(
            seeds=(42,),
            loop_steps=120,
            scaling_steps=120,
            control_steps=120,
            e5_pretrain_steps=120,
            e5_post_steps=30,
            e3_samples=100,
        )


def parse_stages(raw: str) -> tuple[str, ...]:
    stages = tuple(s.strip() for s in raw.split(",") if s.strip()) if raw != "all" else ALL_STAGES
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; expected some of {ALL_STAGES}")
    return tuple(s for s in ALL_STAGES if s in stages)  # canonical order


def run_gpu_stages(stages: Sequence[str], runs_dir: Path, scale: Scale) -> dict[str, object]:
    """e0/e3/e5 on the local torch device. Also the body of the Modal job (`remote reproduce`).

    Returns what each stage produced: e0 run count, the e3 run id, and the e5 multi-seed summary.
    """
    from loopwork.hosts import accelerator, detect_host

    out: dict[str, object] = {}
    print(f"[reproduce] host={detect_host()} accelerator={accelerator()} stages={list(stages)}", flush=True)
    if "e0" in stages:
        from loopwork.lab.sweeps import control_configs, loop_scaling_configs, run_suite, scaling_law_configs

        e0 = [
            *loop_scaling_configs(seeds=scale.seeds, steps=scale.loop_steps, runs_dir=runs_dir),
            *scaling_law_configs(seeds=scale.seeds, steps=scale.scaling_steps, runs_dir=runs_dir),
            *control_configs(seeds=scale.control_seeds, steps=scale.control_steps, runs_dir=runs_dir),
        ]
        run_suite(e0)
        out["e0_runs"] = len(e0)
    if "e3" in stages:
        from loopwork.fws.e3 import run_e3

        out["e3_run"] = run_e3(runs_dir, n_samples=scale.e3_samples)
        print("[reproduce] e3", out["e3_run"], flush=True)
    if "e5" in stages:
        from loopwork.rl.experiment import E5SuiteConfig, run_e5_multi_seed

        cfg = E5SuiteConfig(
            runs_dir=runs_dir,
            pretrain_steps=scale.e5_pretrain_steps,
            post_steps=scale.e5_post_steps,
            concert_elastic_steps=(scale.e5_post_steps * 2) // 3,
        )
        out["e5"] = run_e5_multi_seed(seeds=scale.seeds, cfg=cfg)
    return out


def run_api_stages(stages: Sequence[str], runs_dir: Path, *, providers: Sequence[str] = BENCH_PROVIDERS) -> None:
    from loopwork.arena.benchmark import run_decision_benchmark
    from loopwork.arena.ood_itch import run_ood_itch_benchmark
    from loopwork.arena.providers import DecisionProviderRegistry

    reg = DecisionProviderRegistry()
    live = [p for p in providers if reg.is_live(p)]
    skipped = [p for p in providers if p not in live]
    print(f"[reproduce] live providers: {live}", flush=True)
    if skipped:
        print(f"[reproduce] skipped (no credentials): {skipped}", flush=True)
    try:
        if "e6" in stages:
            run_decision_benchmark(
                reg,
                [*live, *E6_LOOPWORK],
                runs_root=runs_dir,
                export_json=Path("space/assets/decision_benchmark.json"),
                allow_twin_fallback=False,
            )
        if "e7" in stages:
            run_ood_itch_benchmark(
                reg, live, runs_root=runs_dir, export_json=Path("space/assets/ood_itch_benchmark.json")
            )
    finally:
        reg.close()


def rebuild_figures() -> None:
    for cmd in (
        [sys.executable, "paper/make_figures.py"],
        [sys.executable, "-c", "import typst; typst.compile('paper/main.typ', output='paper/proposal.pdf')"],
        [sys.executable, "space/app.py", "--sync-only"],
    ):
        subprocess.run(cmd, check=True)


def launch_modal(stages: Sequence[str], *, quick: bool, detach: bool) -> str:
    """Run the GPU stages on Modal inside White Circle's Halo 1.3.0 image (one NVIDIA H100).

    Runs land on the `halo-runs` volume and are pulled into ./runs with `loopwork sync`.
    Modal needs a payment method on file for any GPU, even when credits pay for it.
    """
    from loopwork.jobs import gpu_app, reproduce_gpu

    scale = "quick" if quick else "full"
    with gpu_app.run(detach=detach):
        if detach:
            return f"spawned {reproduce_gpu.spawn(','.join(stages), scale).object_id}"
        return reproduce_gpu.remote(",".join(stages), scale)


def launch_brev(
    stages: Sequence[str],
    *,
    quick: bool,
    root: Path,
    instance: str | None = None,
    gpu: str = "H100",
    keep: bool = False,
) -> str:
    """Run the GPU stages on NVIDIA Brev inside White Circle's unmodified Halo 1.3.0 image."""
    from loopwork.backends.brev import run_ephemeral_job

    scale = "quick" if quick else "full"
    name, n_files = run_ephemeral_job(
        "reproduce",
        ",".join(stages),
        scale,
        instance=instance,
        gpu=gpu,
        keep=keep,
        dest=root,
    )
    return f"brev {name}: {','.join(stages)} ({scale}) done; pulled {n_files} file(s) into {root}"


def remote_main(stages: str, scale: str) -> None:
    """Entry for `python -m loopwork.remote reproduce <stages> <quick|full>` inside the job."""
    out = Path(os.environ.get("LOOPWORK_OUT", "runs"))
    out.mkdir(parents=True, exist_ok=True)
    run_gpu_stages(parse_stages(stages), out, Scale.quick() if scale == "quick" else Scale())
