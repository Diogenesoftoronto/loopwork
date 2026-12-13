"""Modal jobs. Launch them through the CLI (`loopwork modal ...`), which wraps `<app>.run()`."""

from __future__ import annotations

import time

import modal

from loopwork.cloud import GPU_PRICE, MOUNT, RUNS, committing, halo_image, slim_image, volume
from loopwork.models import MINI_ID

# Separate apps so CPU chores deploy even when GPU functions cannot (e.g. no payment method yet).
cpu_app = modal.App("loopwork-cpu")
gpu_app = modal.App("loopwork-gpu")

EVAL_DATASETS: list[tuple[str, str | None, str]] = [
    ("cais/mmlu", "all", "test"),
    ("allenai/ai2_arc", "ARC-Easy", "test"),
    ("allenai/ai2_arc", "ARC-Challenge", "test"),
    ("EleutherAI/lambada_openai", "en", "test"),
    ("Rowan/hellaswag", None, "validation"),
    ("Salesforce/wikitext", "wikitext-103-raw-v1", "test"),
]


@cpu_app.function(image=slim_image, volumes={MOUNT: volume}, timeout=3 * 3600, cpu=8, memory=16384)
def download(model_id: str = MINI_ID, datasets: bool = True) -> dict[str, object]:
    """CPU-only: fetch weights and eval sets into the volume's HF cache (no GPU billed)."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot_download(
        model_id, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.tiktoken"], max_workers=16
    )
    out: dict[str, object] = {"model_s": round(time.time() - t0)}
    volume.commit()
    for name, cfg, split in EVAL_DATASETS if datasets else []:
        try:
            out[f"{name}:{cfg}:{split}"] = len(load_dataset(name, cfg, split=split))
        except Exception as e:  # report and keep going
            out[f"{name}:{cfg}:{split}"] = f"ERR {type(e).__name__}: {e}"[:160]
    volume.commit()
    return out


@cpu_app.function(image=halo_image, cpu=2, timeout=1800)
def image_info() -> dict[str, str]:
    import importlib.metadata as md

    pkgs = ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "whitehalo")
    out = {}
    for p in pkgs:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "-"
    return out


@gpu_app.function(image=halo_image, gpu="H200", volumes={MOUNT: volume}, timeout=4 * 3600)
def loop_sweep(run_id: str, cfg_json: str) -> str:
    """E1: score Inkling-2-Mini at every pass count. Writes live into /mnt/halo/runs/<run_id>."""
    import os

    from loopwork import remote

    os.environ["LOOPWORK_OUT"] = RUNS
    with committing():
        remote.e1(run_id, cfg_json, "modal-H200", str(GPU_PRICE["H200"]))
    return run_id


@gpu_app.function(image=halo_image, gpu="H100", volumes={MOUNT: volume}, timeout=2 * 3600)
def inkling_clm(head_steps: int = 300) -> str:
    """E4: contrastive decision head on frozen Inkling-2-Mini vs bare Inkling (52.8 GB bf16 fits one H100)."""
    import os
    from pathlib import Path

    os.environ["LOOPWORK_OUT"] = RUNS
    os.environ.setdefault("LOOPWORK_HOST", "modal-H100")
    from loopwork.clm.inkling import run_inkling_clm

    with committing():
        return run_inkling_clm(Path(RUNS), head_steps=head_steps)


@gpu_app.function(image=halo_image, gpu="H100", volumes={MOUNT: volume}, timeout=6 * 3600)
def reproduce_gpu(stages: str, scale: str = "full") -> str:
    """`loopwork reproduce --on modal`: E0/E3/E5 from scratch on one H100 in the Halo image."""
    import os

    os.environ["LOOPWORK_OUT"] = RUNS
    os.environ.setdefault("LOOPWORK_HOST", "modal-H100")
    from loopwork.reproduce import remote_main

    with committing():
        remote_main(stages, scale)
    return f"{stages} ({scale}) done; pull with `loopwork sync`"


@gpu_app.function(image=halo_image, gpu="H200", volumes={MOUNT: volume}, cpu=16, memory=131072, timeout=4 * 3600)
def halo_1gpu_train(
    trainer_kind: str,
    config_yaml_text: str,
    extra_args: tuple[str, ...] = (),
    run_name: str | None = None,
    eval_from: str | None = None,
) -> int:
    """Single-GPU H200 (141GB, EP1, zero DeepEP) Halo SFT launcher with live volume commits.

    With `run_name`, the elastic trainer also streams metrics into `runs/<yyyymmdd-hhmm>-<run_name>`.
    With `eval_from` (a checkpoint dir on the volume), the elastic trainer skips training and only evaluates it."""
    import subprocess
    from pathlib import Path

    from loopwork.elastic.launch import find_sft_script

    cfg_path = Path("/tmp/loopwork_1gpu_config.yaml")
    cfg_path.write_text(config_yaml_text)
    env = _run_env(run_name, "modal-H200")
    if eval_from:
        env["LOOPWORK_EVAL_FROM"] = eval_from
    if trainer_kind == "elastic-sft":
        cmd = ["python3", "-m", "loopwork.elastic.launch", str(cfg_path), *extra_args]
        cwd = find_sft_script().parents[2]
    else:
        cmd = ["python3", str(find_sft_script()), str(cfg_path), *extra_args]
        cwd = find_sft_script().parents[2]
    with committing():
        res = subprocess.run(cmd, check=True, cwd=cwd, env=env)
    return res.returncode


def _run_env(run_name: str | None, host: str) -> dict[str, str]:
    import os

    env = dict(os.environ)
    if run_name:
        env.update(LOOPWORK_OUT=RUNS, LOOPWORK_RUN_NAME=run_name, LOOPWORK_HOST=host)
    return env


@gpu_app.function(image=halo_image, gpu="H100:4", volumes={MOUNT: volume}, cpu=32, memory=262144, timeout=6 * 3600)
def halo_ep4_train(
    trainer_kind: str, config_yaml_text: str, extra_args: tuple[str, ...] = (), run_name: str | None = None
) -> int:
    """Multi-GPU EP4 (4x H100 80GB) Halo launcher with live volume commits.

    `trainer_kind` is a `halo launch` method (`sft`, `grpo/offline`) or `elastic-sft`: Halo's own SFT script with
    the elastic trainer swapped in at runtime (`loopwork.elastic.launch`; the image is not modified)."""
    import subprocess
    from pathlib import Path

    from loopwork.elastic.launch import find_sft_script

    cfg_path = Path("/tmp/loopwork_ep4_config.yaml")
    cfg_path.write_text(config_yaml_text)
    env = _run_env(run_name, "modal-4xH100")
    ep = ["--expert_parallel_size=4"]
    if trainer_kind == "elastic-sft":
        launcher = ["torchrun", "--nproc_per_node", "4", "-m", "loopwork.elastic.launch"]
        cmd = [*launcher, str(cfg_path), *ep, *extra_args]
        cwd = find_sft_script().parents[2]
    else:
        cmd = ["halo", "launch", trainer_kind, str(cfg_path), "--nproc", "4", *ep, *extra_args]
        cwd = None
    with committing():
        res = subprocess.run(cmd, check=True, cwd=cwd, env=env)
    return res.returncode


@gpu_app.function(image=halo_image, gpu="H200", volumes={MOUNT: volume}, cpu=8, memory=131072, timeout=10 * 3600)
def decision_study(cfg_json: str) -> str:
    """E9: one arm (base | e2lora | lora | unfreeze) of the decision-mix depth study on one H200."""
    import os
    from pathlib import Path

    os.environ["LOOPWORK_OUT"] = RUNS
    os.environ.setdefault("LOOPWORK_HOST", "modal-H200")
    from loopwork.clm.decision import StudyConfig, run_study

    with committing():
        return run_study(Path(RUNS), StudyConfig.from_json(cfg_json))


@gpu_app.function(image=halo_image, gpu="H200", volumes={MOUNT: volume}, cpu=8, memory=131072, timeout=2 * 3600)
def decision_checkpoint_eval(cfg_json: str) -> str:
    """E9: score a saved backbone + head on another item set (no training) on one H200."""
    import os
    from pathlib import Path

    os.environ["LOOPWORK_OUT"] = RUNS
    os.environ.setdefault("LOOPWORK_HOST", "modal-H200")
    from loopwork.clm.decision import CheckpointEval, run_checkpoint_eval

    with committing():
        return run_checkpoint_eval(Path(RUNS), CheckpointEval.from_json(cfg_json))
