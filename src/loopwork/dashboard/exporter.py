"""Static HTML + JSON snapshot exporter for the Halo research dashboard."""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from loopwork.dashboard import store


@dataclass(slots=True, frozen=True)
class ExportStats:
    runs: int
    probes: int
    out_dir: Path


def export_snapshot(
    runs_dir: Path,
    out_dir: Path,
    *,
    static_dir: Path | None = None,
    budget_usd: float = 450.0,
    exclude_demo: bool = False,
) -> ExportStats:
    src_static = (static_dir or store.default_static_dir()).resolve()
    resolved_runs = runs_dir.resolve()
    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    static_out = resolved_out / "static"
    data_out = resolved_out / "data"
    if static_out.exists():
        shutil.rmtree(static_out)
    if data_out.exists():
        shutil.rmtree(data_out)

    shutil.copytree(src_static, static_out)
    copied_index = static_out / "index.html"
    if copied_index.exists():
        copied_index.unlink()

    now_iso = datetime.now(UTC).isoformat()
    index_html = (src_static / "index.html").read_text(encoding="utf-8")
    static_flag = (
        f"<script>window.__HALO_STATIC__ = true; window.__HALO_EXPORTED_AT__ = {store.json_dumps(now_iso)};</script>"
    )
    if "<!-- HALO_STATIC_HOOK -->" in index_html:
        index_html = index_html.replace("<!-- HALO_STATIC_HOOK -->", static_flag)
    else:
        index_html = index_html.replace("</head>", f"  {static_flag}\n</head>")
    (resolved_out / "index.html").write_text(index_html, encoding="utf-8")

    include_demo = not exclude_demo
    summaries = store.list_run_summaries(resolved_runs, include_demo=include_demo)
    bundles = store.load_all_evals(resolved_runs, include_demo=include_demo)
    deadfish = store.compute_deadfish_report(resolved_runs, include_demo=include_demo)

    data_out.mkdir(parents=True, exist_ok=True)
    runs_data_out = data_out / "runs"
    runs_data_out.mkdir(parents=True, exist_ok=True)

    manifest = {
        "runs": [asdict(s) for s in summaries],
        "budget_usd": budget_usd,
        "runs_dir": resolved_runs.name,
        "server_time": now_iso,
        "exported_at": now_iso,
        "static": True,
    }
    (data_out / "manifest.json").write_text(store.json_dumps(manifest), encoding="utf-8")
    (data_out / "evals.json").write_text(store.json_dumps({"evals": [asdict(b) for b in bundles]}), encoding="utf-8")
    (data_out / "deadfish.json").write_text(store.json_dumps(deadfish), encoding="utf-8")

    exported_probes = 0
    for s in summaries:
        run = store.find_run(resolved_runs, s.dir_name)
        if run is None:
            continue
        target = runs_data_out / s.dir_name
        target.mkdir(parents=True, exist_ok=True)

        metrics = store.read_metrics_chunk(run, offset=0)
        (target / "metrics.json").write_text(store.json_dumps(asdict(metrics)), encoding="utf-8")

        samples = store.read_samples_chunk(run, offset=0)
        (target / "samples.json").write_text(store.json_dumps(asdict(samples)), encoding="utf-8")

        evals = store.load_run_evals_dict(run)
        (target / "evals.json").write_text(store.json_dumps({"dir_name": s.dir_name, "evals": evals}), encoding="utf-8")

        if s.probe_names:
            p_out = target / "probes"
            p_out.mkdir(parents=True, exist_ok=True)
            for pname in s.probe_names:
                probe = store.load_run_probe(run, pname)
                if probe is not None:
                    (p_out / f"{pname}.json").write_text(
                        store.json_dumps({"dir_name": s.dir_name, "name": pname, "data": asdict(probe)}),
                        encoding="utf-8",
                    )
                    exported_probes += 1

    return ExportStats(runs=len(summaries), probes=exported_probes, out_dir=resolved_out)
