"""`loopwork` command line. Subcommands are small wrappers around the library."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from loopwork.schema import iter_runs, new_run_id

app = typer.Typer(no_args_is_help=True, help="Elastic-depth looped transformers on Halo.")
cloud = typer.Typer(no_args_is_help=True, help="Jobs on Modal (Halo image, H200).")
app.add_typer(cloud, name="modal")
console = Console()

RUNS_DIR = Path("runs")
NOTEBOOKS = Path("notebooks")


def _mount_optional(module: str, name: str, help_: str) -> None:
    """Sub-apps owned by other parts of the codebase; absent ones are skipped, not fatal."""
    try:
        sub = __import__(module, fromlist=["app"]).app
    except ImportError:
        return
    app.add_typer(sub, name=name, help=help_)


_mount_optional("loopwork.lab.cli", "lab", "E0: tiny looped transformers on the local GPU.")
_mount_optional("loopwork.dashboard.cli", "dashboard", "Run dashboard (live) and static export.")


# --- runs ------------------------------------------------------------------------------------------
@app.command()
def runs(root: Path = RUNS_DIR, demo: bool = False) -> None:
    """List runs with status and cost."""
    t = Table("run_id", "exp", "kind", "status", "host", "gpu-h", "$", "tags", box=None)
    total = 0.0
    for r in iter_runs(root, include_demo=demo):
        m = r.meta
        total += m.usd
        style = {"running": "yellow", "done": "green", "failed": "red"}[m.status]
        t.add_row(
            m.run_id,
            m.experiment,
            m.kind,
            f"[{style}]{m.status}",
            m.host,
            f"{m.gpu_hours:.2f}",
            f"{m.usd:.2f}",
            " ".join(m.tags),
        )
    console.print(t)
    console.print(f"total spend: [bold]${total:.2f}")


@app.command()
def sync(
    root: Path = RUNS_DIR,
    watch: Annotated[bool, typer.Option(help="Keep pulling until interrupted.")] = False,
    every: float = 20.0,
) -> None:
    """Pull run files from the Modal volume into ./runs (only files that changed)."""
    from loopwork.cloud import volume

    seen: dict[str, tuple[int, float]] = {}
    while True:
        n = 0
        for e in volume.listdir("runs", recursive=True):
            if e.type.name != "FILE" or seen.get(e.path) == (e.size, e.mtime):
                continue
            dest = root / Path(e.path).relative_to("runs")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"".join(volume.read_file(e.path)))
            seen[e.path] = (e.size, e.mtime)
            n += 1
        console.print(f"[dim]{time.strftime('%H:%M:%S')}[/] synced {n} file(s)")
        if not watch:
            return
        time.sleep(every)


@app.command()
def nb(name: Annotated[str, typer.Argument(help="Notebook stem in notebooks/, e.g. runs")] = "runs") -> None:
    """Open a marimo notebook for editing."""
    subprocess.run(["marimo", "edit", str(NOTEBOOKS / f"{name}.py")], check=False)


@app.command()
def smoke(root: Path = RUNS_DIR, n: int = 64) -> None:
    """Run the full E1 sweep code path locally on a toy Inkling2Loop (random weights) -> runs/_demo-*."""
    import torch

    from loopwork.evals.loop_sweep import SweepConfig, run_sweep
    from loopwork.evals.tiny import VOCAB, CharTokenizer, tiny_mini
    from loopwork.schema import RunMeta, RunWriter

    cfg = SweepConfig(
        passes=(1, 2, 3, 4, 6), n_per_task=n, tasks=("add_2d", "mul_2dx1d"), nll_chunks=8, nll_chunk_len=64
    )
    meta = RunMeta(new_run_id("tiny-e1"), "smoke", "eval", "local", tags=["toy-model"])
    meta.run_id = "_demo-" + meta.run_id
    with RunWriter(root, meta) as w:
        run_sweep(tiny_mini(), CharTokenizer(), cfg, w, text_chunks=torch.randint(1, VOCAB, (8, 64)))
    console.print(f"wrote {root / meta.run_id}")


# --- modal ------------------------------------------------------------------------------------------
@cloud.command("download")
def cloud_download(datasets: bool = True) -> None:
    """Fetch Inkling-2-Mini and eval sets into the volume (CPU container)."""
    from loopwork.jobs import cpu_app, download

    with cpu_app.run():
        console.print(download.remote(datasets=datasets))


@cloud.command("image")
def cloud_image() -> None:
    """Print package versions inside the Halo image."""
    from loopwork.jobs import cpu_app, image_info

    with cpu_app.run():
        console.print(image_info.remote())


@cloud.command("e1")
def cloud_e1(
    passes: str = "1,2,3,4,5,6,8",
    n: Annotated[int, typer.Option(help="Items per task.")] = 400,
    tasks: Annotated[str, typer.Option(help="Comma list; empty = all.")] = "",
    name: str = "e1-loop-sweep",
    detach: Annotated[bool, typer.Option(help="Return immediately; follow with `loopwork sync --watch`.")] = False,
) -> None:
    """E1: loop-depth sweep of Inkling-2-Mini on one H200 (no training)."""
    from loopwork.evals.loop_sweep import SweepConfig
    from loopwork.jobs import gpu_app, loop_sweep

    cfg = SweepConfig(
        passes=tuple(int(x) for x in passes.split(",")), n_per_task=n, tasks=tuple(t for t in tasks.split(",") if t)
    )
    run_id = new_run_id(name)
    payload = cfg.to_json()
    with gpu_app.run(detach=detach):
        if detach:
            call = loop_sweep.spawn(run_id, payload)
            console.print(f"spawned [bold]{run_id}[/] ({call.object_id}); follow with `loopwork sync --watch`")
            return
        loop_sweep.remote(run_id, payload)
    sync(RUNS_DIR)
    console.print(f"done: runs/{run_id}")


# --- baseten ----------------------------------------------------------------------------------------
baseten = typer.Typer(no_args_is_help=True, help="Jobs on Baseten Training (Halo image).")
app.add_typer(baseten, name="baseten")


@baseten.command("probe")
def baseten_probe(gpu: str = "H100", tail: bool = True) -> None:
    """Launch a minutes-long job that reports GPU, driver and package versions."""
    from loopwork.backends.baseten import JobSpec, push

    console.print(push(JobSpec(new_run_id("probe"), ("probe",), gpu=gpu), tail=tail))


@baseten.command("e1")
def baseten_e1(
    passes: str = "1,2,3,4,5,6,8",
    n: Annotated[int, typer.Option(help="Items per task.")] = 400,
    tasks: Annotated[str, typer.Option(help="Comma list; empty = all.")] = "",
    name: str = "e1-loop-sweep",
    gpu: Annotated[str, typer.Option(help="H100 (80GB) fits Mini for inference; H200 for headroom.")] = "H100",
    tail: bool = False,
) -> None:
    """E1 loop sweep on Baseten. Results land in the job's checkpoint dir; pull with `baseten fetch`."""
    from loopwork.backends.baseten import GPU_PRICE, JobSpec, push
    from loopwork.evals.loop_sweep import SweepConfig

    cfg = SweepConfig(passes=tuple(int(x) for x in passes.split(",")), n_per_task=n,
                      tasks=tuple(t for t in tasks.split(",") if t))  # fmt: skip
    run_id = new_run_id(name)
    spec = JobSpec(run_id, ("e1", run_id, cfg.to_json(), f"baseten-{gpu}", str(GPU_PRICE[gpu])), gpu=gpu)
    console.print(push(spec, tail=tail))
    console.print(f"launched [bold]{run_id}[/]")


@baseten.command("fetch")
def baseten_fetch(job_id: str, root: Path = RUNS_DIR) -> None:
    """Download a job's checkpoint files and merge their runs/ into ./runs."""
    import urllib.request

    from loopwork.backends.baseten import checkpoint_urls

    urls = checkpoint_urls(job_id)
    files = [f for f in urls.get("checkpoint_artifacts", urls.get("checkpoints", [])) if isinstance(f, dict)]
    n = 0
    for f in files:
        rel, url = f.get("relative_file_name") or f.get("name", ""), f.get("url", "")
        if not url or "runs/" not in rel:
            continue
        dest = root / rel.split("runs/", 1)[1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            dest.write_bytes(r.read())
        n += 1
    console.print(f"fetched {n} file(s) into {root}" if n else urls)


@app.command("space")
def run_space(host: str = "127.0.0.1", port: int = 7860) -> None:
    """Serve the interactive Loopwork Arena HuggingFace Space locally (live PyTorch CLM + 4 demos)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("loopwork_space_app", Path("space/app.py"))
    if spec is None or spec.loader is None:
        raise typer.Exit(1)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.serve_space(host=host, port=port)


@app.command("repo-sync")
def repo_sync(
    halo_dir: Annotated[Path, typer.Argument(help="Path to your halo-private checkout created by setup.sh.")],
    subdir: str = "experiments/loopwork",
    skip_checkout_verify: bool = False,
) -> None:
    """Verify AGENTS.md rules and sync code + Typst proposal + HF Space into halo-private."""
    from loopwork.competition import check_halo_checkout, sync_into_halo_checkout

    if not skip_checkout_verify:
        rep = check_halo_checkout(halo_dir)
        if not rep.ok:
            for p in rep.problems:
                console.print(f"[red]✗[/] {p}")
            raise typer.Exit(1)
        console.print(f"[green]✓[/] valid halo-private checkout (base_commit={rep.base_commit})")

    n_files, n_bytes = sync_into_halo_checkout(
        Path.cwd(), halo_dir, subdir=subdir, require_valid_checkout=not skip_checkout_verify
    )
    console.print(f"[green]✓[/] synced {n_files} files ({n_bytes / 1e6:.2f} MB) -> {halo_dir / subdir}")
    console.print(
        f"Next: cd {halo_dir} && git add {subdir} && git commit -m 'add loopwork & typst proposal' && git push"
    )


if __name__ == "__main__":
    app()
