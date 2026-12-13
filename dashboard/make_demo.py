#!/usr/bin/env python3
"""Generate realistic demo runs under `runs/_demo-*` using `loopwork.schema.RunWriter`.

Safe to re-run: only writes inside `runs/_demo-*` directories.
"""

from __future__ import annotations

import math
import random
import shutil
from pathlib import Path
from typing import Annotated

import typer

from loopwork.schema import EvalRow, Probe, RunMeta, RunWriter

app = typer.Typer(help="Seed realistic _demo-* runs via loopwork.schema.RunWriter.")


def _reset_dir(runs_dir: Path, run_id: str) -> None:
    target = runs_dir / run_id
    if target.exists():
        shutil.rmtree(target)


def _finalize_demo_meta(
    writer: RunWriter,
    *,
    status: str,
    started: str,
    ended: str | None,
    gpu_hours: float,
    usd: float,
) -> None:
    """Restore realistic historical durations/costs after RunWriter writes the artifacts."""
    if status == "running":
        writer.meta.status = "running"
    elif status == "failed":
        writer.finish("failed")
    else:
        writer.finish("done")
    writer.meta.started = started
    writer.meta.ended = ended
    writer.meta.gpu_hours = gpu_hours
    writer.meta.usd = usd
    writer._write_meta()


def seed_demo_runs(runs_dir: Path) -> list[str]:
    rng = random.Random(42)
    runs_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1) E1: Elastic-depth post-training (done, Modal H200)
    run_id = "_demo-e1-elastic-loop4"
    _reset_dir(runs_dir, run_id)
    meta1 = RunMeta(
        run_id=run_id,
        experiment="E1",
        kind="train",
        host="modal-H200",
        config={
            "model": "thinkingmachines/Inkling-2-Mini",
            "loop_layers": "6..17",
            "train_passes": [1, 2, 3, 4],
            "lr": 2.5e-4,
            "batch_tokens": 131072,
            "elastic_schedule": "uniform-k1-4",
        },
        tags=["elastic-depth", "inkling-mini", "demo"],
        notes="Elastic-depth SFT across k=1..4 passes on layers 6-17; strong monotonic pass scaling.",
    )
    w1 = RunWriter(runs_dir, meta1, usd_per_hour=4.54)
    for i in range(61):
        step = i * 10
        frac = step / 600.0
        lr = 2.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        if step < 40:
            lr = 2.5e-4 * (step + 5) / 45.0
        loss = 2.65 * math.exp(-2.8 * frac) + 0.54 + rng.gauss(0, 0.022)
        grad = 1.45 * math.exp(-1.5 * frac) + 0.32 + abs(rng.gauss(0, 0.06))
        rec: dict[str, float] = {
            "train/loss": round(loss, 4),
            "train/lr": round(lr, 7),
            "train/grad_norm": round(grad, 4),
            "sys/tokens_per_s": round(18400 + rng.gauss(0, 320), 1),
        }
        if step % 20 == 0:
            base = 0.24 + 0.34 * (1.0 - math.exp(-3.1 * frac))
            for k, bonus in [(1, 0.0), (2, 0.095), (3, 0.165), (4, 0.205)]:
                acc = min(0.98, max(0.05, base + bonus * (0.35 + 0.65 * frac) + rng.gauss(0, 0.008)))
                eloss = max(0.35, 2.55 - 1.55 * acc + rng.gauss(0, 0.015))
                rec[f"eval/acc@k{k}"] = round(acc, 4)
                rec[f"eval/loss@k{k}"] = round(eloss, 4)
        w1.log(step, **rec)

    w1.sample(
        200,
        "Compute (17 * 13 + 9) mod 11. Show final integer only.",
        "10",
        {
            "k1": "17 * 13 = 221, + 9 = 230, mod 11 = 9",
            "k2": "221 + 9 = 230; 230 mod 11 = 10",
            "k3": "10",
            "k4": "10",
        },
    )
    w1.sample(
        400,
        "Trace state: x=3; for i in [2,5,4]: x = (x * i + 1) % 7. Output final x.",
        "x = 2",
        {"k1": "x = 5", "k2": "x = 4", "k3": "x = 2", "k4": "x = 2"},
    )
    w1.sample(
        600,
        "Balance brackets and return minimal closing suffix for '([{[('.",
        ")]}])",
        {"k1": ")]})", "k2": ")]}])", "k3": ")]}])", "k4": ")]}])"},
    )
    w1.sample(
        600,
        "Given edges A->B, B->C, C->D, B->E, D->F, shortest path A to F?",
        "A -> B -> C -> D -> F (length 4)",
        {
            "k1": "A -> B -> E -> F (length 3)",
            "k2": "A -> B -> C -> D -> F (length 3)",
            "k3": "A -> B -> C -> D -> F (length 4)",
            "k4": "A -> B -> C -> D -> F (length 4)",
        },
    )
    _finalize_demo_meta(
        w1,
        status="done",
        started="2026-12-07T18:10:00Z",
        ended="2026-12-07T21:34:00Z",
        gpu_hours=3.4,
        usd=15.44,
    )
    created.append(run_id)

    # 2) E1 Dead-fish control: frozen loop recurrence
    run_id = "_demo-e1-ctrl-frozen-loop"
    _reset_dir(runs_dir, run_id)
    meta2 = RunMeta(
        run_id=run_id,
        experiment="E1",
        kind="train",
        host="modal-H200",
        config={
            "model": "thinkingmachines/Inkling-2-Mini",
            "loop_layers": "6..17",
            "train_passes": [1, 2, 3, 4],
            "lr": 2.5e-4,
            "ablation": "frozen-loop-residual-zeroed",
        },
        tags=["control:frozen-loop", "deadfish", "demo"],
        notes="Dead-fish control: extra passes bypass middle block updates; k2..k4 should not beat k1.",
    )
    w2 = RunWriter(runs_dir, meta2, usd_per_hour=4.54)
    for i in range(61):
        step = i * 10
        frac = step / 600.0
        lr = 2.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        loss = 2.68 * math.exp(-2.3 * frac) + 0.89 + rng.gauss(0, 0.025)
        grad = 1.3 * math.exp(-1.1 * frac) + 0.41 + abs(rng.gauss(0, 0.07))
        rec = {
            "train/loss": round(loss, 4),
            "train/lr": round(lr, 7),
            "train/grad_norm": round(grad, 4),
            "sys/tokens_per_s": round(21200 + rng.gauss(0, 350), 1),
        }
        if step % 20 == 0:
            base = 0.23 + 0.31 * (1.0 - math.exp(-2.9 * frac))
            for k in (1, 2, 3, 4):
                acc = min(0.95, max(0.05, base + rng.gauss(0, 0.011)))
                eloss = max(0.5, 2.58 - 1.48 * acc + rng.gauss(0, 0.018))
                rec[f"eval/acc@k{k}"] = round(acc, 4)
                rec[f"eval/loss@k{k}"] = round(eloss, 4)
        w2.log(step, **rec)
    _finalize_demo_meta(
        w2,
        status="done",
        started="2026-12-07T18:15:00Z",
        ended="2026-12-07T20:21:00Z",
        gpu_hours=2.1,
        usd=9.53,
    )
    created.append(run_id)

    # 3) E2: Contrastive LM head (currently running on local RX 6950 XT)
    run_id = "_demo-e2-contrastive-live"
    _reset_dir(runs_dir, run_id)
    meta3 = RunMeta(
        run_id=run_id,
        experiment="E2",
        kind="train",
        host="local-rx6950xt",
        config={
            "model": "thinkingmachines/Inkling-2-Mini",
            "loop_layers": "6..17",
            "contrastive_alpha": 0.15,
            "train_passes": [1, 2, 3, 4],
            "lr": 1.8e-4,
        },
        tags=["contrastive-head", "live", "demo"],
        notes="Contrastive LM head encouraging pass k+1 logits to sharpen over pass k.",
    )
    w3 = RunWriter(runs_dir, meta3, usd_per_hour=0.0)
    for i in range(42):
        step = i * 10
        frac = step / 600.0
        loss = 2.60 * math.exp(-3.0 * frac) + 0.49 + rng.gauss(0, 0.02)
        closs = 0.62 * math.exp(-2.1 * frac) + 0.08 + rng.gauss(0, 0.012)
        rec = {
            "train/loss": round(loss, 4),
            "train/contrastive_loss": round(closs, 4),
            "train/lr": round(1.8e-4 * (1.0 - 0.5 * frac), 7),
            "train/grad_norm": round(1.25 * math.exp(-1.4 * frac) + 0.28 + abs(rng.gauss(0, 0.05)), 4),
            "sys/tokens_per_s": round(6450 + rng.gauss(0, 140), 1),
        }
        if step % 20 == 0:
            base = 0.25 + 0.36 * (1.0 - math.exp(-3.3 * frac))
            for k, bonus in [(1, 0.0), (2, 0.11), (3, 0.19), (4, 0.24)]:
                acc = min(0.98, max(0.05, base + bonus * (0.4 + 0.6 * frac) + rng.gauss(0, 0.009)))
                rec[f"eval/acc@k{k}"] = round(acc, 4)
            for k, kl in [(2, 0.42), (3, 0.24), (4, 0.11)]:
                rec[f"eval/kl_prev@k{k}"] = round(
                    max(0.01, kl * (0.6 + 0.4 * math.exp(-2.0 * frac)) + rng.gauss(0, 0.01)), 4
                )
        w3.log(step, **rec)
    w3.sample(
        400,
        "Find the 3rd prime greater than 40.",
        "47",
        {"k1": "43", "k2": "49", "k3": "47", "k4": "47"},
    )
    w3.sample(
        400,
        "Reverse words in 'looped depth scales compute':",
        "compute scales depth looped",
        {
            "k1": "compute depth scales looped",
            "k2": "compute scales depth looped",
            "k3": "compute scales depth looped",
            "k4": "compute scales depth looped",
        },
    )
    _finalize_demo_meta(
        w3,
        status="running",
        started="2026-12-07T21:40:00Z",
        ended=None,
        gpu_hours=0.85,
        usd=0.0,
    )
    created.append(run_id)

    # 4) E2 Control (failed run)
    run_id = "_demo-e2-ctrl-shuffled"
    _reset_dir(runs_dir, run_id)
    meta4 = RunMeta(
        run_id=run_id,
        experiment="E2",
        kind="train",
        host="modal-H100",
        config={
            "model": "thinkingmachines/Inkling-2-Mini",
            "contrastive_alpha": 0.15,
            "lr": 1.2e-3,
            "control": "shuffled-contrastive-pairs",
        },
        tags=["control:shuffled-pairs", "deadfish", "demo"],
        notes="Diverged at step 140 due to high LR on shuffled contrastive negatives.",
    )
    w4 = RunWriter(runs_dir, meta4, usd_per_hour=3.95)
    for i in range(15):
        step = i * 10
        spike = 1.0 if i < 12 else (2.8 if i == 12 else (8.4 if i == 13 else 24.5))
        w4.log(
            step,
            **{
                "train/loss": round((2.6 - 0.05 * i) * spike, 4),
                "train/contrastive_loss": round(0.68 * spike, 4),
                "train/grad_norm": round(1.8 * spike * spike, 4),
                "eval/acc@k1": round(max(0.05, 0.25 + 0.01 * min(i, 8) - (0.12 if i > 12 else 0)), 4),
                "eval/acc@k4": round(max(0.05, 0.24 + 0.008 * min(i, 8) - (0.15 if i > 12 else 0)), 4),
            },
        )
    _finalize_demo_meta(
        w4,
        status="failed",
        started="2026-12-07T20:45:00Z",
        ended="2026-12-07T21:09:00Z",
        gpu_hours=0.4,
        usd=1.58,
    )
    created.append(run_id)

    # 5) E3: Compute-frontier loop sweep eval with inline dead-fish controls
    run_id = "_demo-e3-loop-sweep"
    _reset_dir(runs_dir, run_id)
    meta5 = RunMeta(
        run_id=run_id,
        experiment="E3",
        kind="eval",
        host="modal-H200",
        config={
            "checkpoint": "_demo-e1-elastic-loop4@step600",
            "passes": [1, 2, 3, 4, 6, 8],
            "n_per_task": 500,
            "controls": ["shuffled-labels", "random-pass-routing"],
        },
        tags=["loop-sweep", "frontier", "demo"],
        notes="Compute-frontier sweep (k=1..8, 24..108 layer calls) with dead-fish controls.",
    )
    w5 = RunWriter(runs_dir, meta5, usd_per_hour=4.54)
    passes_list = [1, 2, 3, 4, 6, 8]
    sweep_rows: list[EvalRow] = []
    task_specs: list[tuple[str, list[float], list[float], str, float, float | None]] = [
        (
            "arith3",
            [0.34, 0.51, 0.64, 0.72, 0.78, 0.80],
            [0.31, 0.32, 0.31, 0.30, 0.32, 0.31],
            "shuffled-labels",
            0.032,
            0.09,
        ),
        (
            "gsm_mini",
            [0.42, 0.55, 0.63, 0.69, 0.73, 0.75],
            [0.40, 0.41, 0.40, 0.42, 0.41, 0.40],
            "shuffled-labels",
            0.030,
            None,
        ),
        (
            "code_trace",
            [0.29, 0.44, 0.58, 0.67, 0.74, 0.77],
            [0.28, 0.29, 0.28, 0.29, 0.27, 0.28],
            "random-pass-routing",
            0.034,
            None,
        ),
        (
            "parity8",
            [0.51, 0.53, 0.55, 0.61, 0.68, 0.71],
            [0.50, 0.50, 0.51, 0.50, 0.50, 0.51],
            "shuffled-labels",
            0.036,
            0.50,
        ),
    ]
    for task, treat_vals, ctrl_vals, ctrl_name, half_ci, chance in task_specs:
        for k, tv, cv in zip(passes_list, treat_vals, ctrl_vals, strict=True):
            lc = 12 + 12 * k
            sweep_rows.append(
                EvalRow(
                    task=task,
                    metric="acc",
                    value=tv,
                    ci_lo=round(tv - half_ci, 4),
                    ci_hi=round(tv + half_ci, 4),
                    n=500,
                    passes=k,
                    layer_calls=lc,
                    control=None,
                    chance=chance,
                )
            )
            sweep_rows.append(
                EvalRow(
                    task=task,
                    metric="acc",
                    value=cv,
                    ci_lo=round(cv - half_ci, 4),
                    ci_hi=round(cv + half_ci, 4),
                    n=500,
                    passes=k,
                    layer_calls=lc,
                    control=ctrl_name,
                    chance=chance,
                )
            )
    w5.eval("loop_sweep", sweep_rows, x="passes")

    bpb_rows: list[EvalRow] = []
    for k in passes_list:
        lc = 12 + 12 * k
        tv = round(1.18 - 0.16 * (1.0 - math.exp(-0.45 * (k - 1))), 4)
        cv = round(1.18 + 0.005 * (k % 2), 4)
        bpb_rows.append(
            EvalRow(
                task="code_valid",
                metric="bpb",
                value=tv,
                ci_lo=round(tv - 0.015, 4),
                ci_hi=round(tv + 0.015, 4),
                n=2000,
                passes=k,
                layer_calls=lc,
                control=None,
            )
        )
        bpb_rows.append(
            EvalRow(
                task="code_valid",
                metric="bpb",
                value=cv,
                ci_lo=round(cv - 0.015, 4),
                ci_hi=round(cv + 0.015, 4),
                n=2000,
                passes=k,
                layer_calls=lc,
                control="frozen-loop",
            )
        )
    w5.eval("bpb_sweep", bpb_rows, x="passes")
    _finalize_demo_meta(
        w5,
        status="done",
        started="2026-12-07T21:50:00Z",
        ended="2026-12-07T22:29:00Z",
        gpu_hours=0.65,
        usd=2.95,
    )
    created.append(run_id)

    # 6) E3 Probes: logit lens, inter-pass KL, expert load per pass
    run_id = "_demo-e3-probes"
    _reset_dir(runs_dir, run_id)
    meta6 = RunMeta(
        run_id=run_id,
        experiment="E3",
        kind="probe",
        host="local-rx6950xt",
        config={
            "checkpoint": "_demo-e1-elastic-loop4@step600",
            "max_passes": 6,
            "num_probes": 256,
        },
        tags=["probe", "logit-lens", "moe-routing", "demo"],
        notes="Logit lens agreement across looped middle layers (6..17), inter-pass KL, and MoE expert load.",
    )
    w6 = RunWriter(runs_dir, meta6, usd_per_hour=0.0)
    layers = [f"L{layer}" for layer in range(6, 18)]
    passes_y = [f"pass {p}" for p in range(1, 7)]

    z_ll: list[list[float]] = []
    for p_idx in range(6):
        row_ll: list[float] = []
        for l_idx in range(12):
            progress = (p_idx * 12 + l_idx) / 71.0
            reentry_dip = -0.06 if (l_idx == 0 and p_idx > 0) else 0.0
            val = 0.08 + 0.90 / (1.0 + math.exp(-6.2 * (progress - 0.44))) + reentry_dip + rng.gauss(0, 0.014)
            row_ll.append(round(min(0.995, max(0.02, val)), 4))
        z_ll.append(row_ll)
    w6.probe(
        Probe(
            name="logit_lens",
            x_label="looped layer (6-17)",
            y_label="pass",
            x=layers,
            y=passes_y,
            z=z_ll,
            value_label="top-1 agreement with final",
        )
    )

    z_kl: list[list[float]] = []
    for i in range(6):
        row_kl: list[float] = []
        for j in range(6):
            if i == j:
                row_kl.append(0.0)
            else:
                dist = abs(i - j)
                scale = math.exp(-0.34 * min(i, j))
                val = 0.58 * scale * (1.0 - math.exp(-0.75 * dist)) + (0.04 if i > j else 0.0)
                row_kl.append(round(val, 4))
        z_kl.append(row_kl)
    w6.probe(
        Probe(
            name="inter_pass_kl",
            x_label="target pass",
            y_label="source pass",
            x=[f"k={p}" for p in range(1, 7)],
            y=[f"k={p}" for p in range(1, 7)],
            z=z_kl,
            value_label="KL(p_src || p_tgt) [nats]",
        )
    )

    experts = [f"E{e:02d}" for e in range(16)]
    z_exp: list[list[float]] = []
    for p_idx in range(6):
        raw: list[float] = []
        for e_idx in range(16):
            pref = 1.0
            if e_idx in (1, 4, 7):
                pref += 1.9 * math.exp(-0.55 * p_idx)
            elif e_idx in (10, 12, 15):
                pref += 2.2 * (p_idx / 5.0)
            elif e_idx in (3, 9):
                pref += 0.9
            raw.append(max(0.15, pref + rng.gauss(0, 0.14)))
        total = sum(raw)
        z_exp.append([round(100.0 * v / total, 2) for v in raw])
    w6.probe(
        Probe(
            name="expert_load",
            x_label="expert",
            y_label="pass",
            x=experts,
            y=passes_y,
            z=z_exp,
            value_label="routing share (%)",
        )
    )
    _finalize_demo_meta(
        w6,
        status="done",
        started="2026-12-07T22:05:00Z",
        ended="2026-12-07T22:14:00Z",
        gpu_hours=0.15,
        usd=0.0,
    )
    created.append(run_id)
    return created


@app.command()
def main(
    runs: Annotated[Path, typer.Option("--runs", help="Target runs directory.")] = Path("runs"),
) -> None:
    created = seed_demo_runs(runs.resolve())
    typer.echo(f"Seeded {len(created)} demo runs in {runs.resolve()}:")
    for name in created:
        typer.echo(f"  - {name}")


if __name__ == "__main__":
    app()
