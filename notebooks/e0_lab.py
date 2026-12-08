import marimo

__generated_with = "0.20.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from loopwork import iter_runs
    from loopwork.lab.scaling import fit_1d_power_law
    from loopwork.lab.sweeps import analyze_e0_runs

    return Path, alt, analyze_e0_runs, fit_1d_power_law, iter_runs, mo, np, pl


@app.cell
def _(mo):
    mo.md(
        """
        # E0 Dead-Fish Lab: Looped Transformers on System-1 Tasks

        Interactive analysis of E0 runs loaded live from `runs/` via `loopwork.iter_runs`:
        1. **Loop scaling & elastic depth** (`fixed_k3` vs `elastic_u14` / `elastic_w14` / `elastic_deepsup` vs `fixed_k1`)
        2. **Scaling laws & iso-compute / iso-parameter baselines**
        3. **Dead-fish controls** (`shuffled-labels`, `frozen-core`, `memorization`, `planted-positive`)
        4. **Mechanistic probes** (`logit_lens` agreement & `interpass_kl`)
        """
    )


@app.cell
def _(Path, iter_runs, pl):
    runs_dir = Path("runs")
    e0_runs = [r for r in iter_runs(runs_dir) if r.meta.experiment in ("E0", "smoke") and r.meta.status == "done"]

    sweep_records: list[dict[str, object]] = []
    meta_records: list[dict[str, object]] = []

    for run in e0_runs:
        m = run.meta
        tags = set(m.tags)
        group = next((t.removeprefix("group:") for t in m.tags if t.startswith("group:")), None)
        arch = next((t.removeprefix("arch:") for t in m.tags if t.startswith("arch:")), None)
        suite = next((t.removeprefix("suite:") for t in m.tags if t.startswith("suite:")), "other")
        ctrl_tag = m.controls[0] if m.controls else None
        label = group or ctrl_tag or arch or m.run_id

        meta_records.append(
            {
                "run_id": m.run_id,
                "experiment": m.experiment,
                "suite": suite,
                "label": label,
                "arch": arch or "looped",
                "control_tag": ctrl_tag or "none",
                "unique_params": int(m.config.get("unique_params", 0)),
                "d_model": int(m.config.get("d_model", 0)),
                "seed": int(m.config.get("seed", 0)),
                "gpu_hours": round(m.gpu_hours, 4),
            }
        )

        evals = run.evals()
        sweep_records.extend(
            {
                "run_id": m.run_id,
                "experiment": m.experiment,
                "suite": suite,
                "label": label,
                "arch": arch or "looped",
                "unique_params": int(m.config.get("unique_params", 0)),
                "seed": int(m.config.get("seed", 0)),
                "task": row.task,
                "metric": row.metric,
                "passes": row.passes,
                "layer_calls": row.layer_calls,
                "value": row.value,
                "ci_lo": row.ci_lo,
                "ci_hi": row.ci_hi,
                "n": row.n,
                "control": row.control or "treatment",
                "chance": row.chance,
                "is_control": bool(m.controls) or (row.control is not None),
                "has_loop_suite": "suite:loop_scaling" in tags,
                "has_scale_suite": "suite:scaling" in tags,
                "has_ctrl_suite": "suite:controls" in tags,
            }
            for row in evals.get("loop_sweep", [])
        )

    meta_df = pl.DataFrame(meta_records) if meta_records else pl.DataFrame()
    sweep_df = pl.DataFrame(sweep_records) if sweep_records else pl.DataFrame()
    return e0_runs, meta_df, runs_dir, sweep_df


@app.cell
def _(meta_df, mo, sweep_df):
    tasks_avail = sorted(sweep_df["task"].unique().to_list()) if len(sweep_df) > 0 else ["all"]
    default_task = "all" if "all" in tasks_avail else tasks_avail[0]
    task_dd = mo.ui.dropdown(options=tasks_avail, value=default_task, label="Task")
    metric_dd = mo.ui.dropdown(options=["acc", "loss"], value="acc", label="Metric")
    run_ids = meta_df["run_id"].to_list() if len(meta_df) > 0 else []
    probe_run_dd = mo.ui.dropdown(options=run_ids, value=run_ids[0] if run_ids else None, label="Probe run")
    controls = (task_dd, metric_dd, probe_run_dd)
    mo.hstack(list(controls))
    return (controls,)


@app.cell
def _(alt, controls, mo, pl, sweep_df):
    task_dd, metric_dd, _ = controls
    mo.md("## 1. Loop Scaling & Elastic Depth (Exp A)")
    if len(sweep_df) == 0:
        loop_chart = mo.md("_No completed runs yet._")
    else:
        sub = sweep_df.filter(
            pl.col("has_loop_suite") & (pl.col("task") == task_dd.value) & (pl.col("metric") == metric_dd.value)
        )
        if len(sub) == 0:
            sub = sweep_df.filter(
                (pl.col("task") == task_dd.value) & (pl.col("metric") == metric_dd.value) & (~pl.col("is_control"))
            )

        agg = (
            sub.group_by(["label", "passes"])
            .agg(
                pl.col("value").mean().alias("mean"),
                pl.col("value").min().alias("lo"),
                pl.col("value").max().alias("hi"),
                pl.col("ci_lo").mean().alias("boot_lo"),
                pl.col("ci_hi").mean().alias("boot_hi"),
                pl.len().alias("seeds"),
            )
            .sort(["label", "passes"])
        )
        band = (
            alt.Chart(agg)
            .mark_errorband()
            .encode(
                x=alt.X("passes:Q", title="Core loop passes (k)", scale=alt.Scale(domain=[1, 8])),
                y=alt.Y("boot_lo:Q", title=metric_dd.value),
                y2="boot_hi:Q",
                color=alt.Color("label:N", title="Training schedule"),
            )
        )
        lines = (
            alt.Chart(agg)
            .mark_line(point=True)
            .encode(
                x="passes:Q",
                y="mean:Q",
                color="label:N",
                tooltip=["label", "passes", alt.Tooltip("mean:Q", format=".4f"), "seeds"],
            )
        )
        horizon = alt.Chart(pl.DataFrame({"k": [4]})).mark_rule(strokeDash=[5, 4], color="gray").encode(x="k:Q")
        loop_chart = (band + lines + horizon).properties(
            width=680,
            height=340,
            title=f"Loop scaling ({task_dd.value}, {metric_dd.value}) — dashed line marks k=4 training horizon",
        )
    loop_chart


@app.cell
def _(alt, fit_1d_power_law, mo, pl, sweep_df):
    import numpy as _np

    mo.md("## 2. Scaling Laws & Iso-Compute / Iso-Parameter Comparisons (Exp B)")
    if len(sweep_df) == 0:
        scale_view = mo.md("_No scaling runs yet._")
    else:
        sc = sweep_df.filter(pl.col("has_scale_suite") & (pl.col("task") == "all") & (pl.col("metric") == "loss"))
        if len(sc) == 0:
            scale_view = mo.md("_No Exp B (`suite:scaling`) runs found yet._")
        else:
            # Compare looped k=3 (D_eff=8) vs nonloop_deep k=1 (D_eff=8) vs nonloop_shallow k=1 (D_eff=4)
            iso = sc.filter(
                ((pl.col("arch") == "looped") & (pl.col("passes") == 3))
                | ((pl.col("arch") != "looped") & (pl.col("passes") == 1))
            )
            iso_agg = (
                iso.group_by(["arch", "unique_params", "layer_calls"])
                .agg(
                    pl.col("value").mean().alias("loss"),
                    pl.col("ci_lo").mean().alias("ci_lo"),
                    pl.col("ci_hi").mean().alias("ci_hi"),
                )
                .sort(["arch", "unique_params"])
            )
            pts = (
                alt.Chart(iso_agg)
                .mark_line(point=True)
                .encode(
                    x=alt.X("unique_params:Q", scale=alt.Scale(type="log"), title="Unique parameters (N)"),
                    y=alt.Y("loss:Q", title="Fresh eval loss (nats, lower is better)"),
                    color=alt.Color("arch:N", title="Architecture"),
                    tooltip=["arch", "unique_params", "layer_calls", alt.Tooltip("loss:Q", format=".4f")],
                )
                .properties(
                    width=680,
                    height=320,
                    title="Loss vs unique parameters: looped (k=3, D=8) vs compute-matched deep (D=8) vs param-matched shallow (D=4)",
                )
            )

            # 1D power-law fit on looped unique params at k=3
            loop_k3 = iso.filter(pl.col("arch") == "looped")
            fit_n = fit_1d_power_law(
                _np.asarray(loop_k3["unique_params"].to_list(), dtype=float),
                _np.asarray(loop_k3["value"].to_list(), dtype=float),
                n_boot=300,
            )
            fit_md = mo.md(
                f"**Looped k=3 power-law fit $L(N) = E + A N^{{-\\alpha}}$**: "
                f"$\\alpha = {fit_n.exponent:.3f}$ (95% CI `[{fit_n.exponent_ci[0]:.3f}, {fit_n.exponent_ci[1]:.3f}]`), "
                f"$E = {fit_n.e_floor:.3f}$, $R^2 = {fit_n.r2:.3f}$ ($n={fit_n.n_points}$)."
                if fit_n.ok
                else "_Need >=3 unique parameter scales for 1D power-law fit._"
            )
            scale_view = mo.vstack([pts, fit_md])
    scale_view


@app.cell
def _(alt, analyze_e0_runs, mo, pl, sweep_df):
    from pathlib import Path as _Path

    runs_dir = _Path("runs")
    mo.md("## 3. Dead-Fish Controls & Planted-Effect Positive Control (Exp C)")
    if len(sweep_df) == 0:
        ctrl_view = mo.md("_No control runs yet._")
    else:
        summary = analyze_e0_runs(runs_dir)
        verdict_rows = [{"control": k, **v} for k, v in summary.deadfish_verdicts.items()]
        verdict_tbl = mo.ui.table(verdict_rows) if verdict_rows else mo.md("_No control verdicts yet._")

        ctrl_df = sweep_df.filter(pl.col("has_ctrl_suite") & (pl.col("metric") == "acc"))
        if len(ctrl_df) > 0:
            ctrl_show = ctrl_df.filter((pl.col("task") == "all") | (pl.col("task") == "khop6"))
            ctrl_agg = (
                ctrl_show.group_by(["control", "task", "passes"])
                .agg(
                    pl.col("value").mean().alias("acc"),
                    pl.col("ci_lo").mean().alias("ci_lo"),
                    pl.col("ci_hi").mean().alias("ci_hi"),
                    pl.col("chance").first().alias("chance"),
                )
                .sort(["control", "passes"])
            )
            c_chart = (
                alt.Chart(ctrl_agg)
                .mark_line(point=True)
                .encode(
                    x=alt.X("passes:Q", title="Core loop passes (k)"),
                    y=alt.Y("acc:Q", title="Accuracy", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("control:N", title="Control"),
                    strokeDash="task:N",
                    tooltip=[
                        "control",
                        "task",
                        "passes",
                        alt.Tooltip("acc:Q", format=".4f"),
                        alt.Tooltip("chance:Q", format=".4f"),
                    ],
                )
                .properties(
                    width=680, height=320, title="Dead-fish controls vs planted-effect positive control (khop6)"
                )
            )
            ctrl_view = mo.vstack([c_chart, verdict_tbl])
        else:
            ctrl_view = verdict_tbl
    ctrl_view


@app.cell
def _(alt, controls, e0_runs, mo, pl):
    _, _, probe_run_dd = controls
    mo.md("## 4. Mechanistic Probes (Logit-Lens Agreement & Inter-Pass KL)")
    sel = next((r for r in e0_runs if r.meta.run_id == probe_run_dd.value), None)
    if sel is None:
        probe_view = mo.md("_Select a run with probes._")
    else:
        probes = sel.probes()
        charts = []
        for pname in ("logit_lens", "interpass_kl", "pass_agreement_by_task"):
            if pname not in probes:
                continue
            pr = probes[pname]
            recs = [
                {"x": str(xv), "y": str(yv), "val": float(pr.z[yi][xi])}
                for yi, yv in enumerate(pr.y)
                for xi, xv in enumerate(pr.x)
            ]
            ch = (
                alt.Chart(pl.DataFrame(recs))
                .mark_rect()
                .encode(
                    x=alt.X("x:N", sort=[str(v) for v in pr.x], title=pr.x_label),
                    y=alt.Y("y:N", sort=[str(v) for v in pr.y], title=pr.y_label),
                    color=alt.Color("val:Q", title=pr.value_label, scale=alt.Scale(scheme="viridis")),
                    tooltip=["y", "x", alt.Tooltip("val:Q", format=".4f")],
                )
                .properties(width=320, height=220, title=f"{sel.meta.run_id}: {pname}")
            )
            charts.append(ch)
        probe_view = mo.hstack(charts) if charts else mo.md("_Selected run has no probes._")
    probe_view


if __name__ == "__main__":
    app.run()
