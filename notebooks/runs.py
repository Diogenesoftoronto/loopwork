import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="loopwork · runs")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import polars as pl

    from loopwork import analysis

    return alt, analysis, mo, pl


@app.cell
def _(mo):
    mo.md("""
    # Runs
    Live view of everything under `runs/` (pull Modal runs with `just pull --watch`).
    Controls (`control:*` tags) are the dead-fish runs: a treatment only counts if it clears them.
    """)


@app.cell
def _(mo):
    root = mo.ui.text(value="runs", label="runs dir")
    demo = mo.ui.switch(value=False, label="include demo runs")
    refresh = mo.ui.refresh(options=["5s", "15s", "60s"], default_interval="15s", label="auto-refresh")
    mo.hstack([root, demo, refresh], justify="start", gap=2)
    return demo, refresh, root


@app.cell
def _(analysis, demo, refresh, root):
    refresh  # re-run on every tick
    runs = analysis.load(root.value, include_demo=demo.value)
    runs_df = analysis.runs_frame(runs)
    return runs, runs_df


@app.cell
def _(mo, runs_df):
    spend = float(runs_df["usd"].sum()) if "usd" in runs_df.columns else 0.0
    gpu_h = float(runs_df["gpu_hours"].sum()) if "gpu_hours" in runs_df.columns else 0.0
    budget = 450.0
    mo.hstack(
        [
            mo.stat(value=str(runs_df.height), label="runs"),
            mo.stat(value=f"{gpu_h:.1f}", label="GPU-hours"),
            mo.stat(value=f"${spend:.2f}", label=f"spent of ${budget:.0f}", caption=f"{100 * spend / budget:.1f}%"),
        ],
        justify="start",
        gap=2,
    )


@app.cell
def _(mo, runs_df):
    table = mo.ui.table(runs_df, selection="multi", label="select runs to compare", page_size=12)
    table
    return (table,)


@app.cell
def _(analysis, runs, table):
    chosen_ids = set(table.value["run_id"].to_list()) if table.value is not None and table.value.height else set()
    chosen = [r for r in runs if r.meta.run_id in chosen_ids] or runs[-3:]
    metrics = analysis.metrics_long(chosen)
    return chosen, metrics


@app.cell
def _(metrics, mo):
    bases = sorted(metrics["base"].unique().to_list()) if metrics.height else []
    default = [b for b in bases if "loss" in b][:2] or bases[:1]
    pick = mo.ui.multiselect(options=bases, value=default, label="metrics")
    smooth = mo.ui.slider(0.0, 0.99, step=0.01, value=0.0, label="EMA", show_value=True)
    logy = mo.ui.switch(label="log y")
    mo.hstack([pick, smooth, logy], justify="start", gap=2)
    return logy, pick, smooth


@app.cell
def _(alt, analysis, logy, metrics, mo, pick, pl, smooth):
    def _chart():
        df = metrics.filter(pl.col("base").is_in(pick.value))
        if df.is_empty():
            return mo.callout("No metrics yet for this selection.", kind="info")
        df = analysis.ema(df, smooth.value).with_columns(series=pl.col("run_id") + " · " + pl.col("metric"))
        y = alt.Y("smooth:Q", title=None, scale=alt.Scale(type="log" if logy.value else "linear"))
        per_k = df.filter(pl.col("k").is_not_null())
        flat = df.filter(pl.col("k").is_null())
        layers = []
        if flat.height:
            layers.append(
                alt.Chart(flat)
                .mark_line()
                .encode(x="step:Q", y=y, color="series:N", tooltip=["series", "step", "value"])
            )
        if per_k.height:
            layers.append(
                alt.Chart(per_k)
                .mark_line(point=True)
                .encode(
                    x="step:Q",
                    y=y,
                    color=alt.Color("k:O", scale=alt.Scale(scheme="viridis"), title="passes k"),
                    strokeDash="run_id:N",
                    tooltip=["run_id", "metric", "step", "value"],
                )
            )
        return (
            alt.layer(*layers)
            .properties(height=320)
            .facet(row=alt.Row("base:N", title=None))
            .resolve_scale(y="independent")
        )

    _chart()


@app.cell
def _(analysis, chosen, mo):
    evals = analysis.evals_long(chosen)
    mo.md("## Evaluations" if evals.height else "")
    return (evals,)


@app.cell
def _(alt, evals, mo, pl):
    def _frontier():
        if not evals.height or "layer_calls" not in evals.columns:
            return mo.md("")
        df = evals.filter(pl.col("layer_calls").is_not_null() & pl.col("metric").is_in(["acc", "exact", "nll"]))
        df = df.with_columns(arm=pl.col("control").fill_null("treatment"))
        base = alt.Chart(df).encode(x=alt.X("layer_calls:Q", title="layer calls per token"))
        band = base.mark_area(opacity=0.18).encode(y="ci_lo:Q", y2="ci_hi:Q", color="arm:N")
        line = base.mark_line(point=True).encode(
            y=alt.Y("value:Q", title=None),
            color=alt.Color(
                "arm:N", scale=alt.Scale(domain=["treatment", "shuffled-key"], range=["#e8590c", "#868e96"])
            ),
            strokeDash=alt.StrokeDash(
                "arm:N", scale=alt.Scale(domain=["treatment", "shuffled-key"], range=[[1, 0], [4, 3]])
            ),
            tooltip=["task", "passes", "value", "ci_lo", "ci_hi", "n", "arm"],
        )
        chance = base.mark_rule(color="#adb5bd", strokeDash=[2, 2]).encode(y="chance:Q")
        return (
            alt.layer(band, line, chance, data=df)
            .properties(width=220, height=160)
            .facet(facet=alt.Facet("task:N", title=None), columns=4)
            .resolve_scale(y="independent")
        )

    _frontier()


@app.cell
def _(alt, chosen, mo, pl):
    def _heatmaps():
        charts = []
        for r in chosen:
            for name, p in r.probes().items():
                rows = [
                    {"x": str(x), "y": str(y), "z": p.z[i][j]} for i, y in enumerate(p.y) for j, x in enumerate(p.x)
                ]
                charts.append(
                    alt.Chart(pl.DataFrame(rows), title=f"{r.meta.run_id} · {name}")
                    .mark_rect()
                    .encode(
                        x=alt.X("x:O", title=p.x_label),
                        y=alt.Y("y:O", title=p.y_label),
                        color=alt.Color("z:Q", title=p.value_label, scale=alt.Scale(scheme="magma")),
                        tooltip=["x", "y", alt.Tooltip("z:Q", format=".4f")],
                    )
                    .properties(width=240, height=200)
                )
        return alt.hconcat(*charts) if charts else mo.md("")

    _heatmaps()


if __name__ == "__main__":
    app.run()
