"""Run data loading and dead-fish analysis built on `loopwork.schema` and `loopwork.stats`."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loopwork.schema import EvalRow, Probe, Run, iter_runs, load_run
from loopwork.stats import CI, overlaps

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
Z95 = 1.959963984540054


@dataclass(slots=True, frozen=True)
class StreamChunk:
    run_id: str
    dir_name: str
    offset: int
    next_offset: int
    truncated: bool
    rows: list[dict[str, Any]]
    bad_lines: int


@dataclass(slots=True, frozen=True)
class RunSummary:
    dir_name: str
    run_id: str
    experiment: str
    kind: str
    status: str
    started: str
    ended: str | None
    elapsed_s: float | None
    host: str
    config: dict[str, Any]
    tags: list[str]
    control_tags: list[str]
    is_control: bool
    is_demo: bool
    gpu_hours: float
    usd: float
    notes: str
    eval_names: list[str]
    probe_names: list[str]
    has_samples: bool
    samples_count: int
    has_metrics: bool
    metrics_bytes: int
    metrics_rows: int
    last_step: int | float | None
    last_t: float | None
    metric_keys: list[str]
    latest_metrics: dict[str, float]


@dataclass(slots=True, frozen=True)
class EvalBundle:
    run_id: str
    dir_name: str
    experiment: str
    is_control: bool
    control_tags: list[str]
    is_demo: bool
    eval_name: str
    data: dict[str, Any]


@dataclass(slots=True, frozen=True)
class MetricEndpoint:
    value: float
    ci_lo: float | None
    ci_hi: float | None
    n: int | None


@dataclass(slots=True, frozen=True)
class DeadfishCheck:
    source: str
    is_demo: bool
    task: str
    metric: str
    x_key: str
    x_val: Any
    treatment_run: str
    control_run: str
    control_label: str
    treatment: MetricEndpoint
    control: MetricEndpoint
    gap: float
    gap_ci_lo: float | None
    gap_ci_hi: float | None
    overlaps: bool | None
    verdict: str


@dataclass(slots=True, frozen=True)
class DeadfishRosterRun:
    run_id: str
    dir_name: str
    kind: str
    status: str
    tags: list[str]
    control_tags: list[str]
    is_demo: bool
    notes: str


@dataclass(slots=True, frozen=True)
class DeadfishExperiment:
    experiment: str
    treatment_runs: list[DeadfishRosterRun]
    control_runs: list[DeadfishRosterRun]
    checks: list[DeadfishCheck]
    summary: dict[str, Any]


def default_static_dir() -> Path:
    """Locate `dashboard/static/` relative to the repository root."""
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "dashboard" / "static"


def sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


def json_dumps(obj: Any) -> str:
    return json.dumps(sanitize_json(obj), allow_nan=False, separators=(",", ":"))


def is_safe_segment(name: str) -> bool:
    return bool(name) and name not in (".", "..") and bool(SAFE_NAME_RE.match(name))


def find_run(runs_dir: Path, run_key: str) -> Run | None:
    """Resolve a run by directory name or `meta.run_id` using `loopwork.schema.load_run`."""
    if not is_safe_segment(run_key):
        return None
    root = runs_dir.resolve()
    direct = (root / run_key).resolve()
    if direct.parent == root and (direct / "meta.json").is_file():
        try:
            return load_run(direct)
        except (OSError, json.JSONDecodeError, TypeError, KeyError):
            return None
    for run in safe_iter_runs(runs_dir, include_demo=True):
        if run_key in (run.meta.run_id, run.dir.name):
            return run
    return None


def safe_iter_runs(runs_dir: Path, *, include_demo: bool = True) -> list[Run]:
    """Iterate valid runs via `loopwork.schema.iter_runs`, skipping half-written dirs."""
    if not runs_dir.is_dir():
        return []
    try:
        return list(iter_runs(runs_dir, include_demo=include_demo))
    except (OSError, json.JSONDecodeError, TypeError, KeyError):
        # Fallback per-directory load if one run has malformed/in-flight meta.json
        runs: list[Run] = []
        for entry in sorted(runs_dir.iterdir()):
            if not (entry / "meta.json").is_file():
                continue
            if not include_demo and entry.name.startswith("_demo"):
                continue
            try:
                runs.append(load_run(entry))
            except (OSError, json.JSONDecodeError, TypeError, KeyError):
                continue
    return runs


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _read_jsonl_since(
    path: Path,
    run: Run,
    offset: int,
    *,
    allow_incomplete_eof: bool,
) -> StreamChunk:
    """Incremental byte-offset reader for append-only JSONL files.

    When `offset == 0` and the file is complete, reads through `loopwork.schema.Run`.
    When `offset > 0` (live polling), reads only newly appended complete lines without
    tearing a concurrent writer's trailing partial line.
    """
    if not path.is_file():
        return StreamChunk(run.meta.run_id, run.dir.name, 0, 0, False, [], 0)

    size = path.stat().st_size
    truncated = False
    if offset < 0 or offset > size:
        offset = 0
        truncated = True
    if offset == size:
        return StreamChunk(run.meta.run_id, run.dir.name, offset, offset, truncated, [], 0)

    # Full read via loopwork.schema.Run when reading from start of a settled file
    if offset == 0 and allow_incomplete_eof:
        try:
            raw_rows = run.metrics() if path.name == "metrics.jsonl" else run.samples()
            rows = [r for r in sanitize_json(raw_rows) if isinstance(r, dict)]
            return StreamChunk(run.meta.run_id, run.dir.name, 0, size, truncated, rows, 0)
        except (OSError, json.JSONDecodeError):
            pass

    with path.open("rb") as fh:
        fh.seek(offset)
        chunk = fh.read()

    last_nl = chunk.rfind(b"\n")
    rows_out: list[dict[str, Any]] = []
    bad_lines = 0

    if last_nl == -1:
        if allow_incomplete_eof:
            text = chunk.decode("utf-8", errors="replace").strip()
            if text:
                try:
                    parsed = sanitize_json(json.loads(text))
                    if isinstance(parsed, dict):
                        rows_out.append(parsed)
                        return StreamChunk(
                            run.meta.run_id,
                            run.dir.name,
                            offset,
                            offset + len(chunk),
                            truncated,
                            rows_out,
                            0,
                        )
                except json.JSONDecodeError:
                    pass
        return StreamChunk(run.meta.run_id, run.dir.name, offset, offset, truncated, [], 0)

    complete = chunk[: last_nl + 1]
    consumed = last_nl + 1
    trailing = chunk[last_nl + 1 :]

    for raw_line in complete.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = sanitize_json(json.loads(line.decode("utf-8", errors="replace")))
            if isinstance(parsed, dict):
                rows_out.append(parsed)
            else:
                bad_lines += 1
        except json.JSONDecodeError:
            bad_lines += 1

    if trailing and allow_incomplete_eof:
        text = trailing.decode("utf-8", errors="replace").strip()
        if text:
            try:
                parsed = sanitize_json(json.loads(text))
                if isinstance(parsed, dict):
                    rows_out.append(parsed)
                    consumed += len(trailing)
            except json.JSONDecodeError:
                pass

    return StreamChunk(
        run.meta.run_id,
        run.dir.name,
        offset,
        offset + consumed,
        truncated,
        rows_out,
        bad_lines,
    )


def read_metrics_chunk(run: Run, offset: int = 0) -> StreamChunk:
    return _read_jsonl_since(
        run.dir / "metrics.jsonl",
        run,
        offset,
        allow_incomplete_eof=run.meta.status != "running",
    )


def read_samples_chunk(run: Run, offset: int = 0) -> StreamChunk:
    return _read_jsonl_since(
        run.dir / "samples.jsonl",
        run,
        offset,
        allow_incomplete_eof=run.meta.status != "running",
    )


def _safe_eval_names(run: Run) -> list[str]:
    try:
        return sorted(run.evals().keys())
    except (OSError, json.JSONDecodeError, TypeError):
        evals_dir = run.dir / "evals"
        if not evals_dir.is_dir():
            return []
        return sorted(p.stem for p in evals_dir.glob("*.json"))


def _safe_probe_names(run: Run) -> list[str]:
    try:
        return sorted(run.probes().keys())
    except (OSError, json.JSONDecodeError, TypeError):
        probes_dir = run.dir / "probes"
        if not probes_dir.is_dir():
            return []
        return sorted(p.stem for p in probes_dir.glob("*.json"))


def _eval_x_key(run: Run, eval_name: str, rows: list[EvalRow]) -> str:
    """Recover the swept `x` field from eval JSON if present (schema.Run.evals omits it)."""
    path = run.dir / "evals" / f"{eval_name}.json"
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("x"), str):
                return raw["x"]
        except (OSError, json.JSONDecodeError):
            pass
    if any(r.passes is not None for r in rows):
        return "passes"
    if any(r.layer_calls is not None for r in rows):
        return "layer_calls"
    return "passes"


def load_run_evals_dict(run: Run) -> dict[str, dict[str, Any]]:
    """Load all eval sweeps for a run via `Run.evals()`, formatted for the API."""
    out: dict[str, dict[str, Any]] = {}
    try:
        evals_map = run.evals()
    except (OSError, json.JSONDecodeError, TypeError):
        return out
    for name, rows in evals_map.items():
        x_key = _eval_x_key(run, name, rows)
        out[name] = {
            "name": name,
            "x": x_key,
            "rows": [asdict(r) for r in rows],
        }
    return out


def load_run_probe(run: Run, probe_name: str) -> Probe | None:
    if not is_safe_segment(probe_name):
        return None
    try:
        probes = run.probes()
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return probes.get(probe_name)


def summarize_run(run: Run, *, now_ts: float | None = None) -> RunSummary:
    meta = run.meta
    now = now_ts if now_ts is not None else datetime.now(UTC).timestamp()

    metrics_chunk = read_metrics_chunk(run, offset=0)
    metric_keys: set[str] = set()
    latest_metrics: dict[str, float] = {}
    last_step: int | float | None = None
    last_t: float | None = None

    for row in metrics_chunk.rows:
        step = row.get("step")
        if isinstance(step, (int, float)) and not isinstance(step, bool):
            last_step = step
        t_val = row.get("t")
        if isinstance(t_val, (int, float)) and not isinstance(t_val, bool):
            last_t = float(t_val)
        for k, v in row.items():
            if k in ("step", "t"):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metric_keys.add(k)
                latest_metrics[k] = float(v)

    samples_chunk = read_samples_chunk(run, offset=0)
    started_ts = _parse_iso(meta.started)
    ended_ts = _parse_iso(meta.ended)
    elapsed_s: float | None = None
    if started_ts is not None:
        end_ref = ended_ts if ended_ts is not None else (now if meta.status == "running" else last_t)
        if end_ref is not None:
            elapsed_s = max(0.0, end_ref - started_ts)

    control_tags = [t for t in meta.tags if t.startswith("control:")]
    return RunSummary(
        dir_name=run.dir.name,
        run_id=meta.run_id,
        experiment=str(meta.experiment),
        kind=str(meta.kind),
        status=str(meta.status),
        started=meta.started,
        ended=meta.ended,
        elapsed_s=elapsed_s,
        host=meta.host,
        config=dict(meta.config),
        tags=list(meta.tags),
        control_tags=control_tags,
        is_control=len(meta.controls) > 0,
        is_demo=run.dir.name.startswith("_demo") or meta.run_id.startswith("_demo"),
        gpu_hours=float(meta.gpu_hours),
        usd=float(meta.usd),
        notes=meta.notes,
        eval_names=_safe_eval_names(run),
        probe_names=_safe_probe_names(run),
        has_samples=len(samples_chunk.rows) > 0,
        samples_count=len(samples_chunk.rows),
        has_metrics=len(metrics_chunk.rows) > 0,
        metrics_bytes=metrics_chunk.next_offset,
        metrics_rows=len(metrics_chunk.rows),
        last_step=last_step,
        last_t=last_t,
        metric_keys=sorted(metric_keys),
        latest_metrics=latest_metrics,
    )


def list_run_summaries(runs_dir: Path, *, include_demo: bool = True) -> list[RunSummary]:
    now = datetime.now(UTC).timestamp()
    runs = safe_iter_runs(runs_dir, include_demo=include_demo)
    summaries = [summarize_run(r, now_ts=now) for r in runs]
    running = sorted(
        (s for s in summaries if s.status == "running"),
        key=lambda s: (s.started, s.dir_name),
        reverse=True,
    )
    other = sorted(
        (s for s in summaries if s.status != "running"),
        key=lambda s: (s.started, s.dir_name),
        reverse=True,
    )
    return running + other


def load_all_evals(runs_dir: Path, *, include_demo: bool = True) -> list[EvalBundle]:
    bundles: list[EvalBundle] = []
    for run in safe_iter_runs(runs_dir, include_demo=include_demo):
        evals = load_run_evals_dict(run)
        control_tags = [t for t in run.meta.tags if t.startswith("control:")]
        is_demo = run.dir.name.startswith("_demo") or run.meta.run_id.startswith("_demo")
        for ename, payload in evals.items():
            bundles.append(
                EvalBundle(
                    run_id=run.meta.run_id,
                    dir_name=run.dir.name,
                    experiment=str(run.meta.experiment),
                    is_control=len(run.meta.controls) > 0,
                    control_tags=control_tags,
                    is_demo=is_demo,
                    eval_name=ename,
                    data=payload,
                )
            )
    return bundles


def _gap_ci(treat: MetricEndpoint, ctrl: MetricEndpoint) -> tuple[float | None, float | None]:
    if treat.ci_lo is None or treat.ci_hi is None or ctrl.ci_lo is None or ctrl.ci_hi is None:
        return None, None
    se_t = abs(treat.ci_hi - treat.ci_lo) / (2.0 * Z95)
    se_c = abs(ctrl.ci_hi - ctrl.ci_lo) / (2.0 * Z95)
    half = Z95 * math.hypot(se_t, se_c)
    gap = treat.value - ctrl.value
    return gap - half, gap + half


def _tail_metric_ci(run: Run, metric_key: str, window: int = 8) -> MetricEndpoint | None:
    rows = read_metrics_chunk(run, offset=0).rows
    vals = [
        float(r[metric_key])
        for r in rows
        if isinstance(r.get(metric_key), (int, float)) and not isinstance(r.get(metric_key), bool)
    ]
    if not vals:
        return None
    tail = vals[-min(window, len(vals)) :]
    mean = sum(tail) / len(tail)
    if len(tail) >= 3:
        var = sum((v - mean) ** 2 for v in tail) / (len(tail) - 1)
        half = Z95 * math.sqrt(var / len(tail))
        return MetricEndpoint(value=mean, ci_lo=mean - half, ci_hi=mean + half, n=len(tail))
    return MetricEndpoint(value=mean, ci_lo=None, ci_hi=None, n=len(tail))


@dataclass(slots=True, frozen=True)
class _EvalCandidate:
    run_id: str
    dir_name: str
    eval_name: str
    is_demo: bool
    task: str
    metric: str
    x_key: str
    x_val: Any
    value: float
    ci_lo: float
    ci_hi: float
    n: int
    control_label: str | None


def compute_deadfish_report(runs_dir: Path, *, include_demo: bool = True) -> dict[str, Any]:
    """Compare treatment vs control per experiment using `loopwork.stats.overlaps`."""
    runs = safe_iter_runs(runs_dir, include_demo=include_demo)
    run_by_dir = {r.dir.name: r for r in runs}
    summaries = [summarize_run(r) for r in runs]
    eval_bundles = load_all_evals(runs_dir, include_demo=include_demo)

    by_exp: dict[str, list[RunSummary]] = {}
    for s in summaries:
        by_exp.setdefault(s.experiment, []).append(s)

    evals_by_exp: dict[str, list[EvalBundle]] = {}
    for b in eval_bundles:
        evals_by_exp.setdefault(b.experiment, []).append(b)

    experiments_out: list[DeadfishExperiment] = []
    for exp_name in sorted(by_exp.keys()):
        exp_runs = by_exp[exp_name]
        treatments = [r for r in exp_runs if not r.is_control]
        controls = [r for r in exp_runs if r.is_control]
        checks: list[DeadfishCheck] = []

        treat_rows: list[_EvalCandidate] = []
        ctrl_rows: list[_EvalCandidate] = []

        for bundle in evals_by_exp.get(exp_name, []):
            x_key = str(bundle.data.get("x") or "passes")
            for row in bundle.data.get("rows", []):
                val = row.get("value")
                ci_lo = row.get("ci_lo")
                ci_hi = row.get("ci_hi")
                if (
                    not isinstance(val, (int, float))
                    or not isinstance(ci_lo, (int, float))
                    or not isinstance(ci_hi, (int, float))
                ):
                    continue
                row_ctrl = row.get("control")
                ctrl_label = (
                    str(row_ctrl) if row_ctrl else (", ".join(bundle.control_tags) if bundle.is_control else None)
                )
                x_val = row.get(x_key)
                if x_val is None:
                    x_val = row.get("passes") if row.get("passes") is not None else row.get("layer_calls")
                cand = _EvalCandidate(
                    run_id=bundle.run_id,
                    dir_name=bundle.dir_name,
                    eval_name=bundle.eval_name,
                    is_demo=bundle.is_demo,
                    task=str(row.get("task") or "default"),
                    metric=str(row.get("metric") or "value"),
                    x_key=x_key,
                    x_val=x_val,
                    value=float(val),
                    ci_lo=float(ci_lo),
                    ci_hi=float(ci_hi),
                    n=int(row.get("n") or 0),
                    control_label=ctrl_label,
                )
                if ctrl_label is not None:
                    ctrl_rows.append(cand)
                else:
                    treat_rows.append(cand)

        seen_pairs: set[tuple[Any, ...]] = set()
        for tr in treat_rows:
            matching = [
                cr for cr in ctrl_rows if cr.task == tr.task and cr.metric == tr.metric and cr.x_val == tr.x_val
            ]
            same_run = [c for c in matching if c.dir_name == tr.dir_name]
            for cr in same_run or matching:
                pair_key = (
                    tr.dir_name,
                    cr.dir_name,
                    tr.eval_name,
                    tr.task,
                    tr.metric,
                    tr.x_val,
                    cr.control_label,
                )
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                ov = overlaps(CI(tr.value, tr.ci_lo, tr.ci_hi), CI(cr.value, cr.ci_lo, cr.ci_hi))
                gap = tr.value - cr.value
                t_end = MetricEndpoint(tr.value, tr.ci_lo, tr.ci_hi, tr.n)
                c_end = MetricEndpoint(cr.value, cr.ci_lo, cr.ci_hi, cr.n)
                gap_lo, gap_hi = _gap_ci(t_end, c_end)
                checks.append(
                    DeadfishCheck(
                        source="eval_inline" if tr.dir_name == cr.dir_name else "eval_cross_run",
                        is_demo=tr.is_demo or cr.is_demo,
                        task=tr.task,
                        metric=tr.metric,
                        x_key=tr.x_key,
                        x_val=tr.x_val,
                        treatment_run=tr.run_id,
                        control_run=cr.run_id,
                        control_label=cr.control_label or "control",
                        treatment=t_end,
                        control=c_end,
                        gap=gap,
                        gap_ci_lo=gap_lo,
                        gap_ci_hi=gap_hi,
                        overlaps=ov,
                        verdict="overlap" if ov else "pass",
                    )
                )

        # Fallback: separate train runs without evals/*.json paired via tail window of metrics.jsonl
        covered_pairs = {(c.treatment_run, c.control_run) for c in checks}
        for tr_sum in treatments:
            if not tr_sum.has_metrics:
                continue
            tr_obj = run_by_dir.get(tr_sum.dir_name)
            if tr_obj is None:
                continue
            for ct_sum in controls:
                if not ct_sum.has_metrics or (tr_sum.run_id, ct_sum.run_id) in covered_pairs:
                    continue
                ct_obj = run_by_dir.get(ct_sum.dir_name)
                if ct_obj is None:
                    continue
                shared = sorted(set(tr_sum.metric_keys) & set(ct_sum.metric_keys))
                eval_keys = [k for k in shared if k.startswith("eval/")]
                chosen = eval_keys[:4] if eval_keys else [k for k in shared if "loss" in k][:2]
                for key in chosen:
                    t_ep = _tail_metric_ci(tr_obj, key)
                    c_ep = _tail_metric_ci(ct_obj, key)
                    if t_ep is None or c_ep is None:
                        continue
                    ov_opt: bool | None = None
                    if (
                        t_ep.ci_lo is not None
                        and t_ep.ci_hi is not None
                        and c_ep.ci_lo is not None
                        and c_ep.ci_hi is not None
                    ):
                        ov_opt = overlaps(
                            CI(t_ep.value, t_ep.ci_lo, t_ep.ci_hi),
                            CI(c_ep.value, c_ep.ci_lo, c_ep.ci_hi),
                        )
                    gap = t_ep.value - c_ep.value
                    gap_lo, gap_hi = _gap_ci(t_ep, c_ep)
                    n_pts = min(t_ep.n or 0, c_ep.n or 0)
                    checks.append(
                        DeadfishCheck(
                            source="metrics_tail_approx",
                            is_demo=tr_sum.is_demo or ct_sum.is_demo,
                            task="stream",
                            metric=key,
                            x_key="tail",
                            x_val=f"last {n_pts} pts",
                            treatment_run=tr_sum.run_id,
                            control_run=ct_sum.run_id,
                            control_label=", ".join(ct_sum.control_tags) or "control",
                            treatment=t_ep,
                            control=c_ep,
                            gap=gap,
                            gap_ci_lo=gap_lo,
                            gap_ci_hi=gap_hi,
                            overlaps=ov_opt,
                            verdict="overlap" if ov_opt is True else ("pass" if ov_opt is False else "no_ci"),
                        )
                    )

        n_overlap = sum(1 for c in checks if c.verdict == "overlap")
        n_pass = sum(1 for c in checks if c.verdict == "pass")
        experiments_out.append(
            DeadfishExperiment(
                experiment=exp_name,
                treatment_runs=[
                    DeadfishRosterRun(
                        r.run_id, r.dir_name, r.kind, r.status, r.tags, r.control_tags, r.is_demo, r.notes
                    )
                    for r in treatments
                ],
                control_runs=[
                    DeadfishRosterRun(
                        r.run_id, r.dir_name, r.kind, r.status, r.tags, r.control_tags, r.is_demo, r.notes
                    )
                    for r in controls
                ],
                checks=checks,
                summary={
                    "total_checks": len(checks),
                    "overlapping": n_overlap,
                    "passing": n_pass,
                    "has_controls": len(controls) > 0 or len(ctrl_rows) > 0,
                },
            )
        )

    return {"experiments": [asdict(e) for e in experiments_out]}
