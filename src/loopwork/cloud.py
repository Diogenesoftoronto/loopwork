"""Modal plumbing shared by every job: images, the volume, prices, live commits.

Every GPU job runs inside Halo's public image, so what we measure is what the judges rerun.
Our own package is attached with `add_local_python_source`, never pip-installed into the image.

Volume layout (`halo-runs`, v2):
  /mnt/halo/hf             HF cache (models, datasets)
  /mnt/halo/runs/<run_id>  run outputs in the loopwork.schema layout
  /mnt/halo/checkpoints    training outputs
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager

import modal

HALO_TAG = "1.3.0"
VOLUME_NAME = "halo-runs"
MOUNT = "/mnt/halo"
RUNS = f"{MOUNT}/runs"
MINI_ID = "thinkingmachines/Inkling-2-Mini"

#: $/GPU-hour (Modal list prices; the guide quotes H100 ~3.95, B200 ~6.25).
GPU_PRICE: dict[str, float] = {"H100": 3.95, "H200": 4.54, "B200": 6.25}

_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{MOUNT}/hf",
    "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets",
    "TMPDIR": f"{MOUNT}/tmp",
    "HALO_DATA_ROOT": MOUNT,
    "HALO_IN_CONTAINER": "1",
}

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

halo_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}")
    .entrypoint([])
    .run_commands(f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_TAG}'")
    .env(_ENV)
    .add_local_python_source("loopwork")
)

slim_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_xet]>=0.34", "datasets>=3.0", "numpy>=1.26", "typer>=0.16", "rich>=13.9")
    .env({"HF_HOME": f"{MOUNT}/hf", "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets"})
    .add_local_python_source("loopwork")
)


@contextmanager
def committing(every_s: float = 30.0) -> Generator[None]:
    """Commit the volume periodically while the body runs (and once at the end), so
    `loopwork sync --watch` sees metrics live instead of only after the job exits."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(every_s):
            volume.commit()

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=5)
        volume.commit()
