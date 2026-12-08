# Halo Looped-Depth Research Dashboard

Run-tracking and visual-debugging observatory for looped-transformer post-training on White Circle Halo (`Inkling-2-Mini`, middle layers 6–17 executed `k` passes).

- **Backend**: pure-stdlib `ThreadingHTTPServer` in `src/loopwork/dashboard/` reading runs through `loopwork.schema` and `loopwork.stats`, exposed via a Typer app (`src/loopwork/dashboard/cli.py`).
- **Frontend**: zero-build plain HTML, CSS, and ES modules in `dashboard/static/`, with vendored `uPlot` and `Newsreader` / `IBM Plex Sans` / `IBM Plex Mono` webfonts in `dashboard/static/vendor/` so it works completely offline and in static exports.

## Quick Start

From the repository root:

```bash
# Seed realistic demo runs under runs/_demo-* (optional; safe to re-run)
uv run python dashboard/make_demo.py --runs runs

# Start the live dashboard server (polls metrics.jsonl every 3s)
uv run python -m loopwork.dashboard serve --port 8765 --runs runs

# Once mounted in loopwork.cli:
uv run loopwork dashboard serve --port 8765 --runs runs
```

Open **http://127.0.0.1:8765**.

### Options

- `--port 8765` — HTTP port (default `8765`)
- `--host 127.0.0.1` — bind host (default `127.0.0.1`)
- `--runs runs` — path to the runs directory (default `runs`)
- `--budget 450` — default USD budget cap for the cost meter (default `$450`, also editable inline in the UI)

## Static Export (HF Spaces / Writeup Snapshot)

Export a self-contained static HTML + JSON bundle with all vendored assets:

```bash
uv run python -m loopwork.dashboard export --out dashboard/export --runs runs
# Or exclude _demo-* runs:
uv run python -m loopwork.dashboard export --out dashboard/export --runs runs --exclude-demo
```

Preview the exported snapshot locally with any static server:

```bash
python3 -m http.server -d dashboard/export 8766
```

## Views

1. **01 Runs** — Filterable table of all runs with status pills (`running`/`done`/`failed`), experiment (`E0`–`E4`, `smoke`), hatched `control:*` badges, host, elapsed time, GPU-hours, USD spend, total cost meter vs configurable budget, and expandable config/latest-scalar drawer.
2. **02 Metrics** — Interactive `uPlot` small-multiples comparing selected runs with EMA smoothing slider, Log-Y toggle, step/elapsed-time X-axis, and automatic grouping of per-loop-pass keys (`*@k<n>`) using a sequential pass color ramp.
3. **03 Compute Frontier** — SVG scaling curves from `evals/*.json` plotting `value` vs `layer_calls` or `passes` per task with 95% CI ribbons, optional chance baselines, and dashed neutral-grey dead-fish control curves.
4. **04 Probes** — High-DPI Canvas heatmaps from `probes/*.json` (logit lens across passes, inter-pass KL, MoE expert routing) with Viridis/Magma/Cividis/RdBu colormaps, transpose/row-normalization toggles, and exact `(x, y, z)` + marginal hover readout.
5. **05 Samples** — Side-by-side per-`k` generations from `samples.jsonl` with word/char LCS diff highlighting against `target` and exact/similarity match badges.
6. **06 Dead-Fish Checks** — Per-experiment audit listing treatment runs beside control runs, gap `Δ` with 95% CI, inline SVG CI interval comparison, and red flags whenever treatment CI overlaps control (checked via `loopwork.stats.overlaps`).

## Data Flow

```text
runs/<run_id>/
  ├── meta.json          ──▶ loopwork.schema.iter_runs / load_run ──▶ GET /api/runs
  ├── metrics.jsonl      ──▶ byte-offset tailer (?offset=N)       ──▶ GET /api/runs/<id>/metrics
  ├── evals/<name>.json  ──▶ Run.evals()                          ──▶ GET /api/evals
  │                                                               └──▶ GET /api/deadfish
  ├── probes/<name>.json ──▶ Run.probes()                         ──▶ GET /api/runs/<id>/probes/<name>
  └── samples.jsonl      ──▶ Run.samples() / byte-offset tailer   ──▶ GET /api/runs/<id>/samples
```

In live mode, `dashboard/static/js/app.js` polls `/api/runs`, `/api/evals`, `/api/deadfish`, and `/api/runs/<id>/metrics?offset=<byte_offset>` every 3 seconds so newly created runs and newly appended steps stream in automatically without re-reading unchanged history or tearing partial concurrent writes.

In static export mode (`window.__HALO_STATIC__ = true`), `dashboard/static/js/api.js` reads the exact same JSON shapes from `./data/` relative paths and disables live polling.
