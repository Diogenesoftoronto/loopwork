set dotenv-load := false

# list recipes
default:
    @just --list

# create/refresh the environment (ROCm torch for the local GPU)
sync:
    uv sync

# lint, format check, type check, tests
check: lint types test

lint:
    uv run ruff check src tests notebooks
    uv run ruff format --check src tests notebooks

fmt:
    uv run ruff check --fix src tests notebooks
    uv run ruff format src tests notebooks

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

# regenerate vector figures from runs/ and compile Typst proposal PDF
paper:
    uv run python paper/make_figures.py
    uv run python -c "import typst; typst.compile('paper/main.typ', output='paper/proposal.pdf')"
