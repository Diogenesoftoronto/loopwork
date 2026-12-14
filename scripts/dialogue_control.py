"""Train the E2 sampled-depth dialogue control on one H200, using the existing halo-runs cache.

From the Loopwork checkout, run `python scripts/dialogue_control.py` in the Modal environment.
For a direct Halo run, use the E2 elastic YAML with --max_steps=300 --elastic_distill_alpha=0.0
and a fresh --output_dir. This preserves both the data seed and the pass sampler seed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

from loopwork.cloud import _ENV, HALO_TAG, MOUNT, RUNS, VOLUME_NAME

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/inkling2-mini-elastic-lora.yaml"
OUTPUT = f"{MOUNT}/checkpoints/e2-mini-ctrl-sampled-no-teacher"
ARGS = ("--max_steps=300", "--elastic_distill_alpha=0.0", f"--output_dir={OUTPUT}")
SOURCE = "/opt/control"
FILES = (
    CONFIG,
    "src/loopwork/__init__.py",
    "src/loopwork/hosts.py",
    "src/loopwork/schema.py",
    "src/loopwork/stats.py",
    "src/loopwork/elastic/__init__.py",
    "src/loopwork/elastic/config.py",
    "src/loopwork/elastic/halo_patch.py",
    "src/loopwork/elastic/launch.py",
    "src/loopwork/elastic/loss.py",
    "src/loopwork/elastic/sampler.py",
)
app = modal.App("loopwork-dialogue-no-teacher")
volume = modal.Volume.from_name(VOLUME_NAME)
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}")
    .entrypoint([])
    .env(
        {
            **_ENV,
            "PYTHONPATH": f"{SOURCE}/src:/workspace",
            "HF_HUB_OFFLINE": "1",
            "LOOPWORK_OUT": RUNS,
            "LOOPWORK_HOST": "modal-H200",
            "LOOPWORK_RUN_NAME": "e2-control-sampled-no-teacher",
        }
    )
)
for file in FILES:
    image = image.add_local_file(ROOT / file, remote_path=f"{SOURCE}/{file}")


@app.function(
    image=image,
    gpu="H200",
    cpu=16,
    memory=131072,
    volumes={MOUNT: volume},
    timeout=94 * 60,
    max_containers=1,
    retries=0,
    include_source=False,
    serialized=True,
)
def train() -> str:
    """Claim a new output directory before launching Halo. Leave existing adapters alone."""
    Path(OUTPUT).mkdir(exist_ok=False)
    volume.commit()
    cmd = ["python3", "-m", "loopwork.elastic.launch", f"{SOURCE}/{CONFIG}", *ARGS]
    try:
        subprocess.run(cmd, cwd="/workspace", check=True)
        checkpoint = Path(OUTPUT) / "checkpoint-300"
        for name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
            if not (checkpoint / name).stat().st_size:
                raise ValueError(f"Empty checkpoint file: {name}")
        return str(checkpoint)
    finally:
        volume.commit()


if __name__ == "__main__":
    with modal.enable_output(), app.run(detach=True):
        call = train.spawn()
        print(f"Training call {call.object_id}, target {OUTPUT}/checkpoint-300", flush=True)
        print(f"Saved {call.get()}", flush=True)
