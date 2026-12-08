"""Tidy (polars) views of run data, shared by marimo notebooks and writeup figures."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import polars as pl

from loopwork.schema import Run, iter_runs

_K = re.compile(r"^(?P<base>.+)@k(?P<k>\d+)$")


def runs_frame(runs: Iterable[Run]) -> pl.DataFrame:
    rows = [
        {
            "run_id": r.meta.run_id,
            "experiment": r.meta.experiment,
            "kind": r.meta.kind,
            "status": r.meta.status,
            "host": r.meta.host,
            "started": r.meta.started,
            "gpu_hours": r.meta.gpu_hours,
            "usd": r.meta.usd,
            "control": ",".join(r.meta.controls) or None,
            "tags": " ".join(r.meta.tags),
        }
        for r in runs
    ]
    return pl.DataFrame(rows) if rows else pl.DataFrame(schema={"run_id": pl.Utf8})


def metrics_long(runs: Iterable[Run]) -> pl.DataFrame:
    """One row per (run, step, metric): columns run_id, step, t, metric, base, k, value.
    `base`/`k` split per-loop-pass keys like `eval/acc@k3` into ("eval/acc", 3)."""
    rows = []
    for r in runs:
        for rec in r.metrics():
            step, t = rec.get("step"), rec.get("t")
            for key, v in rec.items():
                if key in ("step", "t") or not isinstance(v, int | float):
                    continue
                m = _K.match(key)
                rows.append(
                    {
                        "run_id": r.meta.run_id,
                        "step": step,
                        "t": t,
                        "metric": key,
                        "base": m["base"] if m else key,
                        "k": int(m["k"]) if m else None,
                        "value": float(v),
                    }
                )
    schema = {"run_id": pl.Utf8, "step": pl.Int64, "t": pl.Float64, "metric": pl.Utf8, "base": pl.Utf8,
              "k": pl.Int64, "value": pl.Float64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)


def evals_long(runs: Iterable[Run]) -> pl.DataFrame:
    rows = [
        {"run_id": r.meta.run_id, "eval": name, **asdict(row)}
        for r in runs
        for name, rs in r.evals().items()
        for row in rs
    ]
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame(schema={"run_id": pl.Utf8})


def ema(df: pl.DataFrame, alpha: float, *, by: Iterable[str] = ("run_id", "metric")) -> pl.DataFrame:
    """Exponential smoothing per series (alpha=0 means no smoothing)."""
    if alpha <= 0 or df.is_empty():
        return df.with_columns(smooth=pl.col("value"))
    return df.sort("step").with_columns(smooth=pl.col("value").ewm_mean(alpha=1 - alpha).over(list(by)))


def load(root: Path | str = "runs", *, include_demo: bool = False) -> list[Run]:
    return list(iter_runs(root, include_demo=include_demo))
