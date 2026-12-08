"""Experiment suite definitions and scaling/control analysis for E0."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from loopwork.lab.scaling import JointScalingFit, PowerLaw1DFit, fit_1d_power_law, fit_joint_scaling_law
from loopwork.lab.tasks import STANDARD_TASKS
from loopwork.lab.train import TrainConfig, TrainResult, run_experiment
from loopwork.schema import EvalRow, Run, iter_runs


def smoke_config(*, runs_dir: Path = Path("runs")) -> TrainConfig:
    """Fast ~2 min end-to-end smoke test verifying schema, probes, and GPU training."""
    return TrainConfig(
        short_name="e0-smoke-elastic",
        experiment="smoke",
        runs_dir=runs_dir,
        tasks=STANDARD_TASKS,
        d_model=192,
        n_heads=6,
        d_ff=576,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        k_mode="elastic_uniform",
        k_min=1,
        k_max=4,
        steps=4000,
        batch_size=256,
        lr=8.0e-4,
        min_lr=8.0e-5,
        warmup_steps=150,
        amp="none",
        seed=42,
        log_every=200,
        eval_every=800,
        eval_items_per_task=400,
        quick_eval_items_per_task=150,
        extra_tags=("smoke", "suite:smoke"),
        notes="2-minute end-to-end E0 smoke test (elastic k in 1..4 on 5 System-1 tasks).",
    )


def loop_scaling_configs(
    *,
    seeds: Sequence[int] = (42, 43, 44),
    steps: int = 3600,
    runs_dir: Path = Path("runs"),
) -> list[TrainConfig]:
    """Exp A: Fixed k=3 vs elastic k in {1..4} (uniform, weighted, deep-sup) vs fixed k=1."""
    cfgs: list[TrainConfig] = []
    for seed in seeds:
        base = TrainConfig(
            experiment="E0",
            runs_dir=runs_dir,
            tasks=STANDARD_TASKS,
            d_model=192,
            n_heads=6,
            d_ff=576,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            steps=steps,
            batch_size=256,
            lr=8.0e-4,
            min_lr=8.0e-5,
            warmup_steps=150,
            amp="none",
            seed=seed,
            log_every=200,
            eval_every=600,
            eval_items_per_task=600,
            quick_eval_items_per_task=200,
        )
        cfgs.extend(
            [
                replace(
                    base,
                    short_name=f"e0-loop-fixedk3-s{seed}",
                    k_mode="fixed",
                    train_k=3,
                    extra_tags=("suite:loop_scaling", "group:fixed_k3"),
                    notes=f"Exp A fixed k=3 baseline (seed={seed}).",
                ),
                replace(
                    base,
                    short_name=f"e0-loop-elastic-u14-s{seed}",
                    k_mode="elastic_uniform",
                    k_min=1,
                    k_max=4,
                    extra_tags=("suite:loop_scaling", "group:elastic_u14"),
                    notes=f"Exp A elastic uniform k in 1..4 (seed={seed}).",
                ),
                replace(
                    base,
                    short_name=f"e0-loop-elastic-w14-s{seed}",
                    k_mode="elastic_weighted",
                    k_min=1,
                    k_max=4,
                    k_weights=(0.15, 0.20, 0.40, 0.25),
                    extra_tags=("suite:loop_scaling", "group:elastic_w14"),
                    notes=f"Exp A elastic weighted [0.15,0.20,0.40,0.25] anchored at k=3 (seed={seed}).",
                ),
                replace(
                    base,
                    short_name=f"e0-loop-elastic-dsup-s{seed}",
                    k_mode="elastic_deep_sup",
                    k_min=1,
                    k_max=4,
                    extra_tags=("suite:loop_scaling", "group:elastic_deepsup"),
                    notes=f"Exp A elastic deep supervision across all passes k=1..4 per step (seed={seed}).",
                ),
                replace(
                    base,
                    short_name=f"e0-loop-fixedk1-s{seed}",
                    k_mode="fixed",
                    train_k=1,
                    extra_tags=("suite:loop_scaling", "group:fixed_k1", "iso:param_matched_shallow"),
                    notes=f"Exp A fixed k=1 parameter-matched shallow baseline (seed={seed}).",
                ),
            ]
        )
    return cfgs


def scaling_law_configs(
    *,
    seeds: Sequence[int] = (42, 43, 44),
    steps: int = 3200,
    runs_dir: Path = Path("runs"),
) -> list[TrainConfig]:
    """Exp B: Unique params x effective depth x training tokens + compute/param-matched baselines."""
    cfgs: list[TrainConfig] = []

    # Width ladder for looped elastic models (P=1, L=2, C=1): ~0.23M, ~0.92M, ~3.6M, ~11.1M
    width_specs: list[tuple[str, int, int, int, float]] = [
        ("xs", 64, 2, 192, 1.2e-3),
        ("sm", 128, 4, 384, 9.0e-4),
        ("md", 256, 8, 768, 6.0e-4),
        ("lg", 448, 8, 1344, 4.0e-4),
    ]
    for size_tag, d_model, n_heads, d_ff, lr in width_specs:
        # 3 seeds for xs/sm/md, 2 seeds for lg (~11.1M) to stay comfortably within local GPU budget
        run_seeds = seeds if size_tag != "lg" else seeds[:2]
        use_amp = "fp16" if size_tag == "lg" else "none"
        cfgs.extend(
            TrainConfig(
                short_name=f"e0-scale-loop-{size_tag}-s{seed}",
                experiment="E0",
                runs_dir=runs_dir,
                tasks=STANDARD_TASKS,
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                k_mode="elastic_uniform",
                k_min=1,
                k_max=4,
                steps=steps,
                batch_size=256,
                lr=lr,
                min_lr=lr * 0.1,
                warmup_steps=150,
                amp=use_amp,
                seed=seed,
                log_every=200,
                eval_every=400,
                eval_items_per_task=600,
                quick_eval_items_per_task=200,
                eval_passes=(1, 2, 3, 4, 5, 6),
                train_eval_passes=(1, 2, 3, 4),
                run_probes=(seed == seeds[0]),
                extra_tags=("suite:scaling", "arch:looped", f"size:{size_tag}"),
                notes=f"Exp B looped elastic model size={size_tag} d={d_model} (seed={seed}).",
            )
            for seed in run_seeds
        )

    # Compute-matched non-looped deeper baselines (P=1, L=6, C=1, k=1 => D_eff=8 == looped k=3)
    # and param-matched shallower baselines (P=1, L=2, C=1, k=1 => D_eff=4) across xs, sm, md
    for size_tag, d_model, n_heads, d_ff, lr in width_specs[:3]:
        for seed in seeds:
            cfgs.append(
                TrainConfig(
                    short_name=f"e0-scale-deep-{size_tag}-s{seed}",
                    experiment="E0",
                    runs_dir=runs_dir,
                    tasks=STANDARD_TASKS,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    n_prelude=1,
                    n_core=6,
                    n_coda=1,
                    layer_messages=False,
                    k_mode="fixed",
                    train_k=1,
                    steps=steps,
                    batch_size=256,
                    lr=lr,
                    min_lr=lr * 0.1,
                    warmup_steps=150,
                    amp="none",
                    seed=seed,
                    log_every=200,
                    eval_every=400,
                    eval_items_per_task=600,
                    quick_eval_items_per_task=200,
                    eval_passes=(1,),
                    train_eval_passes=(1,),
                    run_probes=False,
                    extra_tags=("suite:scaling", "arch:nonloop_deep", "iso:compute_matched", f"size:{size_tag}"),
                    notes=f"Exp B compute-matched non-looped deep (8 layers, k=1) size={size_tag} (seed={seed}).",
                )
            )
            cfgs.append(
                TrainConfig(
                    short_name=f"e0-scale-shallow-{size_tag}-s{seed}",
                    experiment="E0",
                    runs_dir=runs_dir,
                    tasks=STANDARD_TASKS,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    n_prelude=1,
                    n_core=2,
                    n_coda=1,
                    layer_messages=False,
                    k_mode="fixed",
                    train_k=1,
                    steps=steps,
                    batch_size=256,
                    lr=lr,
                    min_lr=lr * 0.1,
                    warmup_steps=150,
                    amp="none",
                    seed=seed,
                    log_every=200,
                    eval_every=400,
                    eval_items_per_task=600,
                    quick_eval_items_per_task=200,
                    eval_passes=(1,),
                    train_eval_passes=(1,),
                    run_probes=False,
                    extra_tags=("suite:scaling", "arch:nonloop_shallow", "iso:param_matched", f"size:{size_tag}"),
                    notes=f"Exp B param-matched non-looped shallow (4 layers, k=1) size={size_tag} (seed={seed}).",
                )
            )

    return cfgs


def control_configs(
    *,
    seeds: Sequence[int] = (42, 43, 44),
    steps: int = 2800,
    runs_dir: Path = Path("runs"),
) -> list[TrainConfig]:
    """Exp C: Mandatory dead-fish negative controls + planted-effect positive control."""
    cfgs: list[TrainConfig] = []

    for seed in seeds:
        # 1. Shuffled labels negative control (must stay at chance across all k=1..8)
        cfgs.append(
            TrainConfig(
                short_name=f"e0-ctrl-shuffled-s{seed}",
                experiment="E0",
                runs_dir=runs_dir,
                tasks=STANDARD_TASKS,
                d_model=192,
                n_heads=6,
                d_ff=576,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                k_mode="elastic_uniform",
                k_min=1,
                k_max=4,
                steps=2400,
                batch_size=256,
                lr=8.0e-4,
                min_lr=8.0e-5,
                warmup_steps=120,
                amp="none",
                seed=seed,
                shuffled_labels=True,
                control_name="shuffled-labels",
                log_every=200,
                eval_every=600,
                eval_items_per_task=600,
                quick_eval_items_per_task=200,
                run_probes=(seed == seeds[0]),
                extra_tags=("suite:controls",),
                notes=f"Dead-fish control: shuffled labels on train (seed={seed}). Expect chance at every k.",
            )
        )

        # 2. Frozen/random core negative control
        cfgs.append(
            TrainConfig(
                short_name=f"e0-ctrl-frozencore-s{seed}",
                experiment="E0",
                runs_dir=runs_dir,
                tasks=STANDARD_TASKS,
                d_model=192,
                n_heads=6,
                d_ff=576,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                freeze_core=True,
                k_mode="elastic_uniform",
                k_min=1,
                k_max=4,
                steps=steps,
                batch_size=256,
                lr=8.0e-4,
                min_lr=8.0e-5,
                warmup_steps=120,
                amp="none",
                seed=seed,
                control_name="frozen-core",
                log_every=200,
                eval_every=600,
                eval_items_per_task=600,
                quick_eval_items_per_task=200,
                run_probes=(seed == seeds[0]),
                extra_tags=("suite:controls",),
                notes=f"Dead-fish control: frozen random core+messages; only prelude/coda/emb train (seed={seed}).",
            )
        )

        # 3. Memorization control (tiny fixed pool = 128 items/task repeated heavily; eval train_mem vs fresh)
        cfgs.append(
            TrainConfig(
                short_name=f"e0-ctrl-memorization-s{seed}",
                experiment="E0",
                runs_dir=runs_dir,
                tasks=STANDARD_TASKS,
                d_model=192,
                n_heads=6,
                d_ff=576,
                n_prelude=1,
                n_core=2,
                n_coda=1,
                k_mode="elastic_uniform",
                k_min=1,
                k_max=4,
                steps=2400,
                batch_size=256,
                lr=8.0e-4,
                min_lr=8.0e-5,
                warmup_steps=120,
                amp="none",
                seed=seed,
                mem_pool_size=128,
                control_name="memorization",
                log_every=200,
                eval_every=600,
                eval_items_per_task=600,
                quick_eval_items_per_task=200,
                run_probes=(seed == seeds[0]),
                extra_tags=("suite:controls",),
                notes=f"Dead-fish control: finite 128/task pool; compares train_mem vs fresh eval (seed={seed}).",
            )
        )

        # 4. Planted-effect positive control: khop2 on pure 1-layer core (P=0, L=1, C=0, direct recurrence)
        # k=1 has ONLY 1 attention layer (provably cannot execute 2 sequential pointer hops),
        # while k>=2 has >=2 attention layers so looping produces a massive, detectable jump.
        cfgs.append(
            TrainConfig(
                short_name=f"e0-ctrl-planted-khop2-s{seed}",
                experiment="E0",
                runs_dir=runs_dir,
                tasks=("khop2",),
                d_model=192,
                n_heads=6,
                d_ff=576,
                n_prelude=0,
                n_core=1,
                n_coda=0,
                restart_mode="direct",
                layer_messages=False,
                k_mode="elastic_uniform",
                k_min=1,
                k_max=4,
                steps=2400,
                batch_size=256,
                lr=8.0e-4,
                min_lr=8.0e-5,
                warmup_steps=120,
                amp="none",
                seed=seed,
                control_name="planted-positive",
                log_every=200,
                eval_every=600,
                eval_items_per_task=800,
                quick_eval_items_per_task=250,
                eval_passes=(1, 2, 3, 4, 5, 6, 7, 8),
                train_eval_passes=(1, 2, 3, 4),
                run_probes=(seed == seeds[0]),
                extra_tags=("suite:controls", "positive-control"),
                notes=f"Planted-effect positive control: khop2 with P=0,L=1,C=0 direct core (seed={seed}).",
            )
        )

    # 5. Companion negative check on planted task (khop2 shuffled labels)
    cfgs.extend(
        TrainConfig(
            short_name=f"e0-ctrl-planted-shuffled-s{seed}",
            experiment="E0",
            runs_dir=runs_dir,
            tasks=("khop2",),
            d_model=192,
            n_heads=6,
            d_ff=576,
            n_prelude=0,
            n_core=1,
            n_coda=0,
            restart_mode="direct",
            layer_messages=False,
            k_mode="elastic_uniform",
            k_min=1,
            k_max=4,
            steps=1500,
            batch_size=256,
            lr=8.0e-4,
            min_lr=8.0e-5,
            warmup_steps=100,
            amp="none",
            seed=seed,
            shuffled_labels=True,
            control_name="planted-shuffled",
            log_every=200,
            eval_every=500,
            eval_items_per_task=800,
            quick_eval_items_per_task=250,
            eval_passes=(1, 2, 3, 4, 5, 6, 7, 8),
            train_eval_passes=(1, 2, 3, 4),
            run_probes=False,
            extra_tags=("suite:controls",),
            notes=f"Negative twin of planted-positive: khop2 with shuffled labels (seed={seed}).",
        )
        for seed in seeds
    )

    # 6. Architectural ablation on planted task: prelude_msg vs direct on P=0,L=1,C=0 khop2
    cfgs.extend(
        TrainConfig(
            short_name=f"e0-ablate-preludemsg-khop2-s{seed}",
            experiment="E0",
            runs_dir=runs_dir,
            tasks=("khop2",),
            d_model=192,
            n_heads=6,
            d_ff=576,
            n_prelude=0,
            n_core=1,
            n_coda=0,
            restart_mode="prelude_msg",
            layer_messages=True,
            k_mode="elastic_uniform",
            k_min=1,
            k_max=4,
            steps=2400,
            batch_size=256,
            lr=8.0e-4,
            min_lr=8.0e-5,
            warmup_steps=120,
            amp="none",
            seed=seed,
            log_every=200,
            eval_every=600,
            eval_items_per_task=800,
            quick_eval_items_per_task=250,
            eval_passes=(1, 2, 3, 4, 5, 6, 7, 8),
            train_eval_passes=(1, 2, 3, 4),
            run_probes=(seed == seeds[0]),
            extra_tags=("suite:ablation", "restart:prelude_msg"),
            notes=f"Ablation: prelude_msg restart vs direct on P=0,L=1,C=0 khop2 (seed={seed}).",
        )
        for seed in seeds
    )

    return cfgs


def run_suite(configs: Sequence[TrainConfig]) -> list[TrainResult]:
    results: list[TrainResult] = []
    for idx, cfg in enumerate(configs, start=1):
        print(
            f"[{idx}/{len(configs)}] Starting {cfg.short_name} (steps={cfg.steps}, k_mode={cfg.k_mode}) ...", flush=True
        )
        res = run_experiment(cfg)
        acc_str = ", ".join(f"k{r.passes}={r.value:.3f}" for r in res.summary_rows[:6])
        print(
            f"  -> {res.run_id} done in {res.gpu_hours * 60:.2f}m | params={res.params.unique_params:,} | {acc_str}",
            flush=True,
        )
        results.append(res)
    return results


@dataclass(slots=True, frozen=True)
class AnalysisSummary:
    n_runs: int
    loop_scaling_fit_elastic: PowerLaw1DFit
    loop_scaling_fit_shuffled: PowerLaw1DFit
    joint_scaling_fit_looped: JointScalingFit
    deadfish_verdicts: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rows_by_key(run: Run, metric: str, task: str, control: str | None = None) -> list[EvalRow]:
    evals = run.evals()
    rows = evals.get("loop_sweep", [])
    return [r for r in rows if r.metric == metric and r.task == task and r.control == control]


def analyze_e0_runs(runs_dir: Path = Path("runs")) -> AnalysisSummary:
    """Aggregate completed E0 runs, fit power laws with CIs, and score dead-fish controls."""
    runs = [r for r in iter_runs(runs_dir) if r.meta.experiment == "E0" and r.meta.status == "done"]

    # 1. 1D loop scaling fit on elastic_u14 (k=1..4 training range) vs shuffled-labels
    el_k, el_loss = [], []
    sh_k, sh_loss = [], []
    for run in runs:
        tags = set(run.meta.tags)
        if "group:elastic_u14" in tags:
            for r in _rows_by_key(run, "loss", "all", None):
                if r.passes is not None and r.passes <= 4:
                    el_k.append(float(r.passes))
                    el_loss.append(r.value)
        if "control:shuffled-labels" in tags:
            for r in _rows_by_key(run, "loss", "all", "shuffled-labels"):
                if r.passes is not None and r.passes <= 4:
                    sh_k.append(float(r.passes))
                    sh_loss.append(r.value)

    fit_el = fit_1d_power_law(np.array(el_k), np.array(el_loss), n_boot=400, seed=1)
    fit_sh = fit_1d_power_law(np.array(sh_k), np.array(sh_loss), n_boot=400, seed=2)

    # 2. Joint scaling law L(N, D_eff, T) across suite:scaling looped runs (using intermediate + final evals)
    j_n, j_d, j_t, j_l = [], [], [], []
    for run in runs:
        tags = set(run.meta.tags)
        if "suite:scaling" not in tags or "arch:looped" not in tags:
            continue
        cfg = run.meta.config
        n_params = float(cfg.get("unique_params", 0))
        n_pre = int(cfg.get("n_prelude", 1))
        n_core = int(cfg.get("n_core", 2))
        n_coda = int(cfg.get("n_coda", 1))
        for m in run.metrics():
            toks = float(m.get("train/tokens", 0.0))
            if toks <= 0:
                continue
            for k in (1, 2, 3, 4):
                key = f"eval/loss@k{k}"
                if key in m:
                    j_n.append(n_params)
                    j_d.append(float(n_pre + k * n_core + n_coda))
                    j_t.append(toks)
                    j_l.append(float(m[key]))

    joint_fit = (
        fit_joint_scaling_law(np.array(j_n), np.array(j_d), np.array(j_t), np.array(j_l), n_boot=150, seed=3)
        if len(j_l) >= 12
        else JointScalingFit(
            False, 0, 0, 0, 0, (0, 0), 0, (0, 0), 0, (0, 0), 0, (0, 0), 0, (0, 0), 0, (0, 0), 0, (0, 0), 0, 0, 0, 0
        )
    )

    # 3. Dead-fish verdicts
    verdicts: dict[str, dict[str, Any]] = {}

    # Shuffled labels: every k's 95% CI should cover chance (within tiny tolerance) and gain k4-k1 ~ 0
    sh_runs = [r for r in runs if "control:shuffled-labels" in r.meta.tags]
    if sh_runs:
        max_dev = 0.0
        k1_accs, k4_accs = [], []
        chance = 0.0
        for run in sh_runs:
            for r in _rows_by_key(run, "acc", "all", "shuffled-labels"):
                chance = r.chance or chance
                max_dev = max(max_dev, abs(r.value - chance))
                if r.passes == 1:
                    k1_accs.append(r.value)
                elif r.passes == 4:
                    k4_accs.append(r.value)
        delta = float(np.mean(k4_accs) - np.mean(k1_accs)) if k1_accs and k4_accs else 0.0
        passed = max_dev < 0.025 and abs(delta) < 0.015
        verdicts["shuffled-labels"] = {
            "verdict": "PASS" if passed else "FAIL",
            "chance": round(chance, 4),
            "max_abs_dev_from_chance": round(max_dev, 4),
            "mean_k4_minus_k1": round(delta, 4),
            "run_ids": [r.meta.run_id for r in sh_runs],
        }

    # Frozen core
    fc_runs = [r for r in runs if "control:frozen-core" in r.meta.tags]
    if fc_runs:
        k1_accs, k4_accs = [], []
        for run in fc_runs:
            for r in _rows_by_key(run, "acc", "all", "frozen-core"):
                if r.passes == 1:
                    k1_accs.append(r.value)
                elif r.passes == 4:
                    k4_accs.append(r.value)
        delta = float(np.mean(k4_accs) - np.mean(k1_accs)) if k1_accs and k4_accs else 0.0
        verdicts["frozen-core"] = {
            "verdict": "PASS" if delta < 0.03 else "FAIL",
            "mean_acc_k1": round(float(np.mean(k1_accs)), 4) if k1_accs else 0.0,
            "mean_acc_k4": round(float(np.mean(k4_accs)), 4) if k4_accs else 0.0,
            "mean_k4_minus_k1": round(delta, 4),
            "run_ids": [r.meta.run_id for r in fc_runs],
        }

    # Memorization
    mem_runs = [r for r in runs if "control:memorization" in r.meta.tags]
    if mem_runs:
        tr_k3, fr_k3 = [], []
        for run in mem_runs:
            tr_k3.extend(r.value for r in _rows_by_key(run, "acc", "all", "memorization-train") if r.passes == 3)
            fr_k3.extend(r.value for r in _rows_by_key(run, "acc", "all", "memorization-fresh") if r.passes == 3)
        gap = float(np.mean(tr_k3) - np.mean(fr_k3)) if tr_k3 and fr_k3 else 0.0
        verdicts["memorization"] = {
            "verdict": "PASS" if gap > 0.15 else "FAIL",
            "train_mem_acc_k3": round(float(np.mean(tr_k3)), 4) if tr_k3 else 0.0,
            "fresh_acc_k3": round(float(np.mean(fr_k3)), 4) if fr_k3 else 0.0,
            "mem_gap_k3": round(gap, 4),
            "run_ids": [r.meta.run_id for r in mem_runs],
        }

    # Planted positive control
    pp_runs = [r for r in runs if "control:planted-positive" in r.meta.tags]
    if pp_runs:
        k1_accs, k4_accs = [], []
        for run in pp_runs:
            for r in _rows_by_key(run, "acc", "khop2", "planted-positive"):
                if r.passes == 1:
                    k1_accs.append(r.value)
                elif r.passes == 4:
                    k4_accs.append(r.value)
        gain = float(np.mean(k4_accs) - np.mean(k1_accs)) if k1_accs and k4_accs else 0.0
        verdicts["planted-positive"] = {
            "verdict": "PASS" if gain > 0.20 else "FAIL",
            "khop2_acc_k1": round(float(np.mean(k1_accs)), 4) if k1_accs else 0.0,
            "khop2_acc_k4": round(float(np.mean(k4_accs)), 4) if k4_accs else 0.0,
            "gain_k4_minus_k1": round(gain, 4),
            "run_ids": [r.meta.run_id for r in pp_runs],
        }

    return AnalysisSummary(
        n_runs=len(runs),
        loop_scaling_fit_elastic=fit_el,
        loop_scaling_fit_shuffled=fit_sh,
        joint_scaling_fit_looped=joint_fit,
        deadfish_verdicts=verdicts,
    )
