set dotenv-load := false

# list recipes
default:
    @just --list

# create/refresh the env; torch follows the machine (NVIDIA CUDA, AMD ROCm, else CPU) or `just sync cuda`
sync torch="auto":
    #!/usr/bin/env bash
    set -euo pipefail
    t="{{torch}}"
    if [ "$t" = auto ]; then
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then t=cuda
        elif [ -e /dev/kfd ] && command -v rocminfo >/dev/null 2>&1; then t=rocm
        else t=cpu; fi
    fi
    echo "torch build: $t"
    uv sync --group "torch-$t"

# re-run everything from scratch: `just reproduce` locally, `just reproduce modal` for a Halo H100 (+ `--quick`)
reproduce on="local" *args="":
    uv run loopwork reproduce --on {{on}} {{args}}

# lint, format check, type check, tests
check: lint types test

lint:
    uv run ruff check src tests notebooks paper/*.py scripts/eval_inkling.py scripts/export_eval.py scripts/check_overlap.py space/app.py
    uv run ruff format --check src tests notebooks paper/*.py scripts/eval_inkling.py scripts/export_eval.py scripts/check_overlap.py space/app.py

fmt:
    uv run ruff check --fix src tests notebooks paper/*.py scripts/eval_inkling.py scripts/export_eval.py scripts/check_overlap.py space/app.py
    uv run ruff format src tests notebooks paper/*.py scripts/eval_inkling.py scripts/export_eval.py scripts/check_overlap.py space/app.py

types:
    uv run ty check

test:
    uv run pytest -q

# list runs and spend
runs:
    uv run loopwork runs

# pull run files from the Modal volume (add --watch to follow)
pull *args:
    uv run loopwork sync {{args}}

# E1 loop sweep on Modal (one H200). e.g. `just e1 --n 50 --passes 1,3`
e1 *args:
    uv run loopwork modal e1 {{args}}

# open a marimo notebook (runs, e1_loop_sweep, e0_lab)
nb name="runs":
    uv run marimo edit notebooks/{{name}}.py

# serve a notebook read-only as an app
app name="runs":
    uv run marimo run notebooks/{{name}}.py

# live dashboard
dash port="8765":
    uv run loopwork dashboard serve --port {{port}} --runs runs

# Verify the public score vectors, redraw the figure and build the report and Space files
paper:
    uv run python paper/build.py

# Recompute all paper tables on the original analysis machine, then rebuild the report
paper-results:
    uv run python paper/aggregate.py
    just paper

# regenerate vector figures from runs/, compile Typst proposal PDF, and sync HF Space assets
proposal:
    uv run python paper/make_figures.py
    uv run python -c "import typst; typst.compile('paper/main.typ', output='paper/proposal.pdf')"
    uv run python space/app.py --sync-only

# serve Loopwork Arena HuggingFace Space locally (live PyTorch CLM + 4 interactive demos)
space port="7860":
    uv run python space/app.py --port {{port}}

# render social video cuts (16:9, 9:16, 4:5), the Space cut and social stills, then sync the Space media kit
media *aspects="all":
    uv run python -m loopwork.arena.broadcast {{aspects}}
    uv run python space/app.py --sync-only

# build research.notorganic.info into build/research-site (refresh the dashboard snapshot first with `just site-snapshot`)
site:
    uv run python site/build.py --out build/research-site

# re-export the run dashboard snapshot the research site serves
site-snapshot:
    uv run loopwork dashboard export --out site/snapshot/dashboard --exclude-demo
    rm -rf site/snapshot/dashboard/static
