"""Modal jobs. Launch them through the CLI (`loopwork modal ...`), which wraps `<app>.run()`."""

from __future__ import annotations

import time

import modal

from loopwork.cloud import GPU_PRICE, MINI_ID, MOUNT, RUNS, committing, halo_image, slim_image, volume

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


def load_mini(model_id: str = MINI_ID):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    path = snapshot_download(model_id, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    return model, tok


@gpu_app.function(image=halo_image, gpu="H200", volumes={MOUNT: volume}, timeout=4 * 3600)
def loop_sweep(run_id: str, cfg_json: str) -> str:
    """E1: score Inkling-2-Mini at every pass count. Writes live into /mnt/halo/runs/<run_id>."""
    import json

    import torch

    from loopwork.evals.loop_sweep import SweepConfig, run_sweep
    from loopwork.schema import RunMeta, RunWriter

    cfg = SweepConfig.from_json(cfg_json)
    raw = json.loads(cfg_json)
    meta = RunMeta(
        run_id,
        "E1",
        "eval",
        "modal-H200",
        config={"model": MINI_ID, **raw},
        tags=["loop-sweep", "no-training"],
        notes="Raw-text prompts, right-padded batches, BOS prepended.",
    )
    with committing(), RunWriter(RUNS, meta, usd_per_hour=GPU_PRICE["H200"]) as w:
        t0 = time.time()
        model, tok = load_mini()
        w.meta.config |= {
            "load_s": round(time.time() - t0),
            "weights_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        }
        run_sweep(model, tok, cfg, w)
    return run_id
