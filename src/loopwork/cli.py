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
_mount_optional("loopwork.arena.cli", "arena", "E6: /v1/systemone decision benchmark, Quake DM & video demos.")
_mount_optional("loopwork.data.cli", "data", "Synthetic decision data with answers known for sure.")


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


@cloud.command("decision")
def cloud_decision(
    arms: Annotated[str, typer.Option(help="Comma list of base,e2lora,lora,unfreeze (one H200 each, in parallel).")] = (
        "base,e2lora,lora,unfreeze"
    ),
    data_dir: Annotated[str, typer.Option(help="Volume dir written by `loopwork data export-decision`.")] = (
        "/mnt/halo/data/decisions/e9"
    ),
    n_train: Annotated[int | None, typer.Option()] = None,
    n_eval: Annotated[int | None, typer.Option()] = None,
    lr_lora: Annotated[float, typer.Option(help="Backbone learning rate for the lora arm.")] = 2e-4,
    lr_unfreeze: Annotated[float, typer.Option(help="Backbone learning rate for the unfreeze arm.")] = 2e-5,
    epochs: Annotated[float, typer.Option()] = 1.0,
    smoke: Annotated[bool, typer.Option(help="Tiny sizes, to check every code path end to end.")] = False,
) -> None:
    """E9: the decision mix at loop depth 1-4; frozen + CLM head vs E2 LoRA vs LoRA vs unfrozen core (detached)."""
    from loopwork.clm.decision import StudyConfig
    from loopwork.jobs import decision_study, gpu_app

    with gpu_app.run(detach=True):
        for arm in [a for a in arms.split(",") if a]:
            cfg = StudyConfig(
                arm=arm,
                data_dir=data_dir,
                n_train=n_train,
                n_eval=n_eval,
                lr_backbone={"lora": lr_lora, "unfreeze": lr_unfreeze}.get(arm),
                epochs=epochs,
                wikitext_chunks=2 if smoke else 24,
                smoke=smoke,
            )
            call = decision_study.spawn(cfg.to_json())
            console.print(f"spawned E9 {arm}: {call.object_id}")
    console.print("follow with `loopwork sync --watch`")


E9_BEST = {
    "base": "20261210-0732-e9-decision-base",
    "e2lora": "20261210-0732-e9-decision-e2lora",
    "lora": "20261210-0736-e9-decision-lora-lr0.0003",
    "unfreeze": "20261210-0736-e9-decision-unfreeze-lr3e-05",
}


@cloud.command("decision-eval")
def cloud_decision_eval(
    data_dir: Annotated[
        str, typer.Option(help="Volume dir holding items_<set>.jsonl.")
    ] = "/mnt/halo/data/decisions/local",
    sets: Annotated[str, typer.Option(help="Comma list of item sets.")] = "local",
    backbones: Annotated[
        str, typer.Option(help="Comma list of base,e2lora,lora,unfreeze.")
    ] = "base,e2lora,lora,unfreeze",
    label: Annotated[str, typer.Option(help="Run-name label.")] = "local",
) -> None:
    """E9: score the saved best backbone + head of each arm on another item set (one H200 each, detached)."""
    from loopwork.clm.decision import CheckpointEval
    from loopwork.jobs import decision_checkpoint_eval, gpu_app

    with gpu_app.run(detach=True):
        for bb in [b for b in backbones.split(",") if b]:
            cfg = CheckpointEval(
                backbone=bb, source_run=E9_BEST[bb], data_dir=data_dir, sets=tuple(sets.split(",")), label=label
            )
            console.print(f"spawned E9 eval {bb}: {decision_checkpoint_eval.spawn(cfg.to_json()).object_id}")


@cloud.command("clm-inkling")
def cloud_clm_inkling(
    head_steps: Annotated[int, typer.Option(help="AdamW steps per contrastive head.")] = 300,
    detach: Annotated[bool, typer.Option(help="Return immediately; follow with `loopwork sync --watch`.")] = False,
) -> None:
    """E4: train the CLM head on frozen Inkling-2-Mini and score it against bare Inkling on E6/E7 (1x H100)."""
    from loopwork.jobs import gpu_app, inkling_clm

    with gpu_app.run(detach=detach):
        if detach:
            console.print(f"spawned {inkling_clm.spawn(head_steps).object_id}; follow with `loopwork sync --watch`")
            return
        run_id = inkling_clm.remote(head_steps)
    sync(RUNS_DIR)
    console.print(f"done: runs/{run_id}")


@cloud.command("e2")
def cloud_e2(
    config: Annotated[Path, typer.Option(help="Halo 1-GPU YAML config.")] = Path(
        "configs/inkling2-mini-elastic-lora.yaml"
    ),
    trainer: Annotated[
        str, typer.Option(help="elastic-sft (Loopwork elastic trainer in Halo's SFT script) or sft.")
    ] = "elastic-sft",
    max_steps: Annotated[int | None, typer.Option(help="Optional --max_steps override for Halo SFT.")] = 25,
    eval_from: Annotated[
        str | None,
        typer.Option(help="Volume checkpoint dir (e.g. /mnt/halo/checkpoints/x/checkpoint-300): eval it, no training."),
    ] = None,
    detach: Annotated[bool, typer.Option()] = False,
) -> None:
    """Launch 1x H200 (EP1, zero DeepEP) Elastic LoRA SFT on Inkling-2-Mini inside Halo 1.3.0."""
    from loopwork.jobs import gpu_app, halo_1gpu_train

    yaml_txt = config.read_text()
    extra: tuple[str, ...] = (f"--max_steps={max_steps}",) if max_steps is not None else ()
    run_name = "e2-" + config.stem.removeprefix("inkling2-mini-")
    if eval_from:
        run_name += "-eval"
        extra = (*extra, f"--output_dir={eval_from.rstrip('/')}-eval")
    with gpu_app.run(detach=detach):
        if detach:
            call = halo_1gpu_train.spawn(trainer, yaml_txt, extra, run_name, eval_from)
            console.print(f"spawned 1xH200 E2 {run_name} ({call.object_id}); follow with `loopwork sync --watch`")
            return
        halo_1gpu_train.remote(trainer, yaml_txt, extra, run_name, eval_from)


@cloud.command("ep4")
def cloud_ep4(
    config: Annotated[Path, typer.Option(help="Halo YAML config.")] = Path(
        "configs/inkling2-mini-ep4-expert-lora.yaml"
    ),
    trainer: Annotated[
        str, typer.Option(help="sft, grpo/offline, or elastic-sft (Loopwork trainer in Halo's SFT script).")
    ] = "sft",
    max_steps: Annotated[int | None, typer.Option(help="Optional --max_steps override for Halo SFT.")] = None,
    detach: Annotated[bool, typer.Option()] = False,
) -> None:
    """Launch a 4x H100 (EP4) multi-GPU Halo training job on Modal."""
    from loopwork.jobs import gpu_app, halo_ep4_train

    yaml_txt = config.read_text()
    extra = (f"--max_steps={max_steps}",) if max_steps is not None else ()
    run_name = "e2-" + config.stem.removeprefix("inkling2-mini-")
    with gpu_app.run(detach=detach):
        if detach:
            call = halo_ep4_train.spawn(trainer, yaml_txt, extra, run_name)
            console.print(f"spawned 4xH100 EP4 {run_name} ({call.object_id}); follow with `loopwork sync --watch`")
            return
        halo_ep4_train.remote(trainer, yaml_txt, extra, run_name)


# --- baseten ----------------------------------------------------------------------------------------
baseten = typer.Typer(no_args_is_help=True, help="Baseten: Training jobs and clean-checkout Sandboxes.")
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


@baseten.command("sandbox-reproduce")
def baseten_sandbox_reproduce(
    ref: Annotated[str, typer.Option(help="Git ref of the public repo to check out.")] = "master",
    stages: Annotated[str, typer.Option(help="Stages to run in the sandbox (CPU only).")] = "e6,e7",
    quick: bool = False,
    dest: Path = Path("build/sandbox-repro"),
    keep: Annotated[bool, typer.Option(help="Keep the sandbox for debugging.")] = False,
) -> None:
    """Clean-checkout reproduction in a Baseten Sandbox (needs BASETEN_API_KEY; `uv run --group baseten`)."""
    from loopwork.backends.baseten_sandbox import sandbox_reproduce

    console.print(sandbox_reproduce(ref=ref, stages=stages, quick=quick, dest=dest, keep=keep))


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


# --- brev -------------------------------------------------------------------------------------------
brev_app = typer.Typer(no_args_is_help=True, help="NVIDIA Brev: Halo 1.3.0 container jobs via the brev CLI.")
app.add_typer(brev_app, name="brev")


@brev_app.command("create")
def brev_create(
    name: str = "loopwork-h100",
    gpu: str = "H100",
    types: Annotated[str, typer.Option(help="Comma-separated Brev instance types (overrides GPU defaults).")] = "",
    dry_run: bool = False,
) -> None:
    """Create a Brev container instance running White Circle's unmodified Halo 1.3.0 image."""
    from loopwork.backends.brev import create_instance

    parsed = tuple(t.strip() for t in types.split(",") if t.strip()) or None
    inst = create_instance(name, gpu=gpu, instance_types=parsed, dry_run=dry_run)
    console.print(f"{'dry-run' if dry_run else 'ready'}: [bold]{inst}[/]")


@brev_app.command("delete")
def brev_delete(name: str) -> None:
    """Delete a Brev instance to stop billing."""
    from loopwork.backends.brev import delete_instance

    delete_instance(name)
    console.print(f"deleted [bold]{name}[/]")


@brev_app.command("probe")
def brev_probe(
    instance: Annotated[str | None, typer.Option(help="Reuse an existing Brev instance name.")] = None,
    gpu: str = "H100",
    keep: Annotated[bool, typer.Option(help="Keep a newly created instance after the job finishes.")] = False,
    root: Path = RUNS_DIR,
) -> None:
    """Verify GPU, driver, and Halo image package versions on a Brev instance."""
    from loopwork.backends.brev import run_ephemeral_job

    name, n_files = run_ephemeral_job("probe", instance=instance, gpu=gpu, keep=keep, dest=root)
    console.print(f"brev {name}: probe done; pulled {n_files} file(s) into {root}")


@brev_app.command("clm-inkling")
def brev_clm_inkling(
    head_steps: Annotated[int, typer.Option(help="AdamW steps per contrastive head.")] = 300,
    instance: Annotated[str | None, typer.Option(help="Reuse an existing Brev instance name.")] = None,
    gpu: str = "H100",
    keep: Annotated[bool, typer.Option(help="Keep a newly created instance after the job finishes.")] = False,
    root: Path = RUNS_DIR,
) -> None:
    """E4: train the CLM head on frozen Inkling-2-Mini and score against bare Inkling on Brev."""
    from loopwork.backends.brev import run_ephemeral_job

    name, n_files = run_ephemeral_job("clm-inkling", str(head_steps), instance=instance, gpu=gpu, keep=keep, dest=root)
    console.print(f"brev {name}: clm-inkling done; pulled {n_files} file(s) into {root}")


@brev_app.command("e1")
def brev_e1(
    passes: str = "1,2,3,4,5,6,8",
    n: Annotated[int, typer.Option(help="Items per task.")] = 400,
    tasks: Annotated[str, typer.Option(help="Comma list; empty = all.")] = "",
    name: str = "e1-loop-sweep",
    instance: Annotated[str | None, typer.Option(help="Reuse an existing Brev instance name.")] = None,
    gpu: str = "H100",
    keep: Annotated[bool, typer.Option(help="Keep a newly created instance after the job finishes.")] = False,
    root: Path = RUNS_DIR,
) -> None:
    """E1: loop-depth sweep of Inkling-2-Mini on a Brev GPU."""
    from loopwork.backends.brev import GPU_PRICE, run_ephemeral_job
    from loopwork.evals.loop_sweep import SweepConfig

    cfg = SweepConfig(
        passes=tuple(int(x) for x in passes.split(",")),
        n_per_task=n,
        tasks=tuple(t for t in tasks.split(",") if t),
    )
    run_id = new_run_id(name)
    price = str(GPU_PRICE.get(gpu.upper(), 3.24))
    inst, n_files = run_ephemeral_job(
        "e1",
        run_id,
        cfg.to_json(),
        f"brev-{gpu.upper()}",
        price,
        instance=instance,
        gpu=gpu,
        keep=keep,
        dest=root,
    )
    console.print(f"brev {inst}: {run_id} done; pulled {n_files} file(s) into {root}")


@brev_app.command("pull")
def brev_pull(instance: str, root: Path = RUNS_DIR) -> None:
    """Pull `/tmp/loopwork/runs` from a Brev instance into ./runs."""
    from loopwork.backends.brev import pull_runs

    n_files = pull_runs(instance, dest=root)
    console.print(f"pulled {n_files} file(s) from {instance} into {root}")


@app.command("reproduce")
def reproduce(
    stages: Annotated[str, typer.Option(help="Comma list of e0,e3,e5,e6,e7,figures, or 'all'.")] = "all",
    on: Annotated[str, typer.Option(help="Where e0/e3/e5 run: local (CUDA, ROCm or CPU), modal, or brev.")] = "local",
    quick: Annotated[bool, typer.Option(help="Minutes-long smoke of every code path at tiny scale.")] = False,
    detach: Annotated[bool, typer.Option(help="--on modal: return immediately, then `loopwork sync`.")] = False,
    instance: Annotated[str | None, typer.Option(help="--on brev: reuse an existing Brev instance name.")] = None,
    gpu: Annotated[str, typer.Option(help="--on brev: GPU family (H100, H200, A100, L40S).")] = "H100",
    keep: Annotated[bool, typer.Option(help="--on brev: keep a newly created instance after finishing.")] = False,
    root: Path = RUNS_DIR,
) -> None:
    """Re-run every experiment from scratch. See loopwork/reproduce.py for the stage list."""
    from loopwork import reproduce as rp

    chosen = rp.parse_stages(stages)
    gpu_stages = [s for s in chosen if s in rp.GPU_STAGES]
    if gpu_stages and on == "modal":
        console.print(rp.launch_modal(gpu_stages, quick=quick, detach=detach))
        if detach:
            return
        sync(root)
    elif gpu_stages and on == "brev":
        console.print(rp.launch_brev(gpu_stages, quick=quick, root=root, instance=instance, gpu=gpu, keep=keep))
    elif gpu_stages and on == "local":
        rp.run_gpu_stages(gpu_stages, root, rp.Scale.quick() if quick else rp.Scale())
    elif gpu_stages:
        raise typer.BadParameter(f"--on must be local, modal, or brev, got {on!r}")
    api = [s for s in chosen if s in rp.API_STAGES]
    if api:
        rp.run_api_stages(api, root)
    if "figures" in chosen:
        rp.rebuild_figures()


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


@app.command("plan-multigpu")
def plan_multigpu(
    seq_len: int = 8192,
    steps: int = 300,
    e1_delta: Annotated[float, typer.Option(help="Measured E1 acc(k=3) - acc(k=1).")] = 0.12,
    e2_smoke_gap: Annotated[float, typer.Option(help="Attention-only smoke gap to k=3.")] = 0.045,
    pass12_kl: Annotated[float, typer.Option(help="Measured Pass 1->2 KL (nats).")] = 0.42,
) -> None:
    """Compare 1-GPU vs. Multi-GPU (EP2/EP4/EP8) VRAM, speed, and USD cost + post-test adaptation plan."""
    from loopwork.multigpu import compare_candidate_topologies, recommend_post_test_plan

    t = Table(
        "Topology",
        "Weights/GPU",
        "Peak/Cap GiB",
        "Fits?",
        "Merged HF?",
        "Step (s)",
        f"{steps}-Step Hrs",
        "$/hr",
        f"Total $ ({steps} st)",
        box=None,
    )
    for row in compare_candidate_topologies(seq_len=seq_len, total_steps=steps):
        fits_s = "[green]YES[/]" if row.fits_vram else "[red]OOM[/]"
        mrg_s = "[green]YES[/]" if row.merged_hf_export_supported else "[yellow]adapter[/]"
        t.add_row(
            row.label,
            f"{row.static_weights_gib_per_gpu:.1f} GiB",
            f"{row.peak_allocated_gib_per_gpu:.1f} / {row.vram_limit_gib:.0f}",
            fits_s,
            mrg_s,
            f"{row.step_time_s:.1f}s",
            f"{row.wall_hours_300_steps:.2f}h",
            f"${row.usd_per_hour_cluster:.2f}",
            f"[bold]${row.total_usd_300_steps:.2f}[/]" if row.fits_vram else "—",
        )
    console.print(t)

    plan = recommend_post_test_plan(
        e1_k3_minus_k1_acc=e1_delta,
        e2_smoke_attn_gap_to_k3=e2_smoke_gap,
        pass1_to_pass2_kl_nats=pass12_kl,
    )
    console.print(
        f"\n[bold teal]Recommended Post-Test Adaptation:[/] {plan.topology} -> [bold]{plan.recommended_config}[/]"
    )
    console.print(f"Trainable targets: {', '.join(plan.trainable_targets)}  |  step_mode={plan.step_mode}")
    for r in plan.rationale:
        console.print(f"  • {r}")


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
