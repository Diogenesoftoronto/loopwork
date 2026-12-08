"""Name the machine a run executes on, so run metadata never claims hardware it didn't use.

`LOOPWORK_HOST` overrides detection (remote backends set it, e.g. `baseten-H100`). Otherwise the
label is `local-<gpu name>`: the GPU name torch reports (NVIDIA CUDA or AMD ROCm), or `cpu`.
"""

from __future__ import annotations

import os
import re


def accelerator() -> str:
    """`cuda`, `rocm` or `cpu`: which torch backend is actually available here."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    return "rocm" if getattr(torch.version, "hip", None) else "cuda"


def detect_host() -> str:
    override = os.environ.get("LOOPWORK_HOST", "").strip()
    if override:
        return override
    if accelerator() == "cpu":
        return "local-cpu"
    import torch

    name = torch.cuda.get_device_name(0)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "gpu"
    return f"local-{slug}"  # e.g. local-nvidia-h100-80gb-hbm3, local-amd-radeon-graphics
