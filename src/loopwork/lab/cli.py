"""Typer CLI for E0 local lab (`loopwork lab ...`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from loopwork.lab.sweeps import (
    analyze_e0_runs,
    control_configs,
    loop_scaling_configs,
    run_suite,
    scaling_law_configs,
    smoke_config,
)
from loopwork.lab.tasks import STANDARD_TASKS
from loopwork.lab.train import AmpMode, KMode, TrainConfig, run_experiment
from loopwork.schema import Experiment

app = typer.Typer(help="E0 dead-fish lab: tiny looped decoder, synthetic System-1 tasks, and controls.")


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _parse_str_tuple(raw: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


@app.command()
def smoke(
    runs_dir: Annotated[Path, typer.Option(help="Directory for run outputs.")] = Path("runs"),
) -> None:
    """Run a ~2-minute end-to-end smoke test verifying schema, probes, and GPU training."""
    res = run_experiment(smoke_config(runs_dir=runs_dir))
    typer.echo(f"Smoke run complete: {res.run_id} ({res.gpu_hours * 60:.2f} min, {res.params.unique_params:,} params)")
    for row in res.summary_rows:
        typer.echo(f"  k={row.passes} L={row.layer_calls} acc={row.value:.4f} [{row.ci_lo:.4f}, {row.ci_hi:.4f}]")


@app.command()
def train(
    *,
    short_name: Annotated[str, typer.Option()] = "e0-custom",
    experiment: Annotated[Experiment, typer.Option()] = "E0",
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
    tasks: Annotated[str, typer.Option()] = ",".join(STANDARD_TASKS),
    d_model: Annotated[int, typer.Option()] = 192,
    n_heads: Annotated[int, typer.Option()] = 6,
    d_ff: Annotated[int, typer.Option()] = 576,
    n_prelude: Annotated[int, typer.Option()] = 1,
    n_core: Annotated[int, typer.Option()] = 2,
    n_coda: Annotated[int, typer.Option()] = 1,
    k_mode: Annotated[KMode, typer.Option()] = "elastic_uniform",
    train_k: Annotated[int, typer.Option()] = 3,
    k_min: Annotated[int, typer.Option()] = 1,
    k_max: Annotated[int, typer.Option()] = 4,
    steps: Annotated[int, typer.Option()] = 2000,
    batch_size: Annotated[int, typer.Option()] = 256,
    lr: Annotated[float, typer.Option()] = 1.8e-3,
    amp: Annotated[AmpMode, typer.Option()] = "fp16",
    seed: Annotated[int, typer.Option()] = 42,
    freeze_core: Annotated[bool, typer.Option()] = False,
    shuffled_labels: Annotated[bool, typer.Option()] = False,
    mem_pool_size: Annotated[int | None, typer.Option()] = None,
    control_name: Annotated[str | None, typer.Option()] = None,
    eval_passes: Annotated[str, typer.Option()] = "1,2,3,4,5,6,7,8",
    notes: Annotated[str, typer.Option()] = "",
) -> None:
    """Train a single E0 looped transformer run."""
    cfg = TrainConfig(
        short_name=short_name,
        experiment=experiment,
        runs_dir=runs_dir,
        tasks=_parse_str_tuple(tasks),
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_prelude=n_prelude,
        n_core=n_core,
        n_coda=n_coda,
        k_mode=k_mode,
        train_k=train_k,
        k_min=k_min,
        k_max=k_max,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        min_lr=lr * 0.1,
        amp=amp,
        seed=seed,
        freeze_core=freeze_core,
        shuffled_labels=shuffled_labels,
        mem_pool_size=mem_pool_size,
        control_name=control_name,
        eval_passes=_parse_int_tuple(eval_passes),
        notes=notes,
    )
    res = run_experiment(cfg)
    typer.echo(f"Finished {res.run_id} | {res.gpu_hours * 60:.2f} min | {res.params.unique_params:,} params")
    for row in res.summary_rows:
        typer.echo(f"  k={row.passes} L={row.layer_calls} acc={row.value:.4f} [{row.ci_lo:.4f}, {row.ci_hi:.4f}]")


@app.command()
def sweep(
    suite: Annotated[str, typer.Option(help="loop | scaling | all")] = "loop",
    seeds: Annotated[str, typer.Option()] = "42,43,44",
    steps: Annotated[int, typer.Option()] = 3600,
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
) -> None:
    """Run Exp A (loop scaling), Exp B (scaling laws + iso-compute), or both."""
    seed_tup = _parse_int_tuple(seeds)
    cfgs: list[TrainConfig] = []
    if suite in ("loop", "all"):
        cfgs.extend(loop_scaling_configs(seeds=seed_tup, steps=steps, runs_dir=runs_dir))
    if suite in ("scaling", "all"):
        cfgs.extend(scaling_law_configs(seeds=seed_tup, steps=min(steps, 3200), runs_dir=runs_dir))
    if not cfgs:
        raise typer.BadParameter(f"Unknown suite '{suite}'; expected loop, scaling, or all.")
    run_suite(cfgs)


@app.command()
def controls(
    seeds: Annotated[str, typer.Option()] = "42,43,44",
    steps: Annotated[int, typer.Option()] = 2800,
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
) -> None:
    """Run Exp C: shuffled-labels, frozen-core, memorization, and planted-positive controls."""
    cfgs = control_configs(seeds=_parse_int_tuple(seeds), steps=steps, runs_dir=runs_dir)
    run_suite(cfgs)


@app.command()
def analyze(
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
    out: Annotated[Path | None, typer.Option(help="Optional path to save analysis JSON.")] = None,
) -> None:
    """Fit scaling laws with bootstrap CIs and report dead-fish control verdicts."""
    summary = analyze_e0_runs(runs_dir=runs_dir)
    payload = summary.to_dict()
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
    typer.echo(json.dumps(payload, indent=2))


@app.command("e5")
def e5_rl(
    seeds: Annotated[str, typer.Option(help="Comma-separated random seeds.")] = "42,43,44",
    pretrain_steps: Annotated[int, typer.Option()] = 3200,
    post_steps: Annotated[int, typer.Option()] = 750,
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
) -> None:
    """Run E5: Traditional GRPO vs. Elastic Self-Distillation vs. Elastic + Loop-GRPO in concert."""
    from loopwork.rl.experiment import E5SuiteConfig, run_e5_multi_seed

    cfg = E5SuiteConfig(
        runs_dir=runs_dir,
        pretrain_steps=pretrain_steps,
        post_steps=post_steps,
        concert_elastic_steps=(post_steps * 2) // 3,
    )
    summary = run_e5_multi_seed(seeds=_parse_int_tuple(seeds), cfg=cfg)
    typer.echo(json.dumps(summary, indent=2))


@app.command("e3")
def e3_sampler(
    n_samples: Annotated[int, typer.Option(help="Draws per sampler setting on the exact posterior.")] = 1000,
    gpu_tokens: Annotated[int, typer.Option()] = 32,
    n_queries: Annotated[int, typer.Option()] = 3,
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
) -> None:
    """Run E3: projection sampler benchmark (exact-posterior TV + loop-speculative wall clock)."""
    from loopwork.fws.e3 import run_e3

    typer.echo(run_e3(runs_dir, n_samples=n_samples, gpu_tokens=gpu_tokens, n_queries=n_queries))
