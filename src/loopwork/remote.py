"""In-container entrypoint, identical on every backend: `python -m loopwork.remote <job> ...`.

Depends only on what Halo's image already has (torch, transformers, datasets) plus loopwork's
stdlib/numpy core, so a job runs the same on Modal, Baseten or a bare GPU box.

    python -m loopwork.remote probe
    python -m loopwork.remote e1 <run_id> <cfg_json> <host> <usd_per_hour>
    python -m loopwork.remote reproduce <e0,e3,e5> <quick|full>

Outputs go to $LOOPWORK_OUT (set by the backend), in the loopwork.schema layout.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def out_dir() -> Path:
    p = Path(os.environ.get("LOOPWORK_OUT", "runs"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def probe() -> dict[str, object]:
    """Cheap capability check: GPU, driver, package versions, disk."""
    import importlib.metadata as md

    import torch

    info: dict[str, object] = {"python": platform.python_version(), "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info |= {"gpu": p.name, "gpu_mem_gb": round(p.total_memory / 1e9, 1), "n_gpu": torch.cuda.device_count()}
    for pkg in ("torch", "transformers", "trl", "peft", "datasets", "whitehalo"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = None
    info["nvidia_smi"] = subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True, check=False
    ).stdout.strip()
    info["disk"] = subprocess.run(
        ["df", "-h", str(out_dir())], capture_output=True, text=True, check=False
    ).stdout.strip()
    (out_dir() / "probe.json").write_text(json.dumps(info, indent=1))
    return info


def e1(run_id: str, cfg_json: str, host: str, usd_per_hour: str) -> None:
    import torch

    from loopwork.evals.loop_sweep import SweepConfig, run_sweep
    from loopwork.models import MINI_ID, load_mini
    from loopwork.schema import RunMeta, RunWriter

    cfg = SweepConfig.from_json(cfg_json)
    meta = RunMeta(
        run_id,
        "E1",
        "eval",
        host,
        config={"model": MINI_ID, **json.loads(cfg_json)},
        tags=["loop-sweep", "no-training"],
        notes="Raw-text prompts, right-padded batches, BOS prepended.",
    )
    with RunWriter(out_dir(), meta, usd_per_hour=float(usd_per_hour)) as w:
        t0 = time.time()
        model, tok = load_mini()
        w.meta.config |= {
            "load_s": round(time.time() - t0),
            "weights_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        }
        run_sweep(model, tok, cfg, w)


def reproduce(stages: str, scale: str = "full") -> None:
    from loopwork.reproduce import remote_main

    remote_main(stages, scale)


def clm_inkling(head_steps: str = "300") -> str:
    from loopwork.clm.inkling import run_inkling_clm

    return run_inkling_clm(out_dir(), head_steps=int(head_steps))


JOBS = {"probe": probe, "e1": e1, "reproduce": reproduce, "clm-inkling": clm_inkling}

if __name__ == "__main__":
    job, *args = sys.argv[1:]
    print(json.dumps(JOBS[job](*args), default=str) if job == "probe" else JOBS[job](*args), flush=True)
