"""Launch independent Halo-image checks. Only code files go to Modal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("loopwork-controlled-comparisons")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
for src in (
    "scripts/eval_inkling.py",
    "scripts/control_eval.py",
    "src/loopwork/models.py",
    "src/loopwork/data/schema.py",
    "src/loopwork/clm/decision.py",
    "src/loopwork/elastic/sampler.py",
    "src/loopwork/elastic/config.py",
):
    image = image.add_local_file(ROOT / src, remote_path="/opt/eval/" + src)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": modal.Volume.from_name("halo-runs")},
    serialized=True,
    timeout=1250,
    retries=0,
    max_containers=6,
    include_source=False,
)
def evaluate(checkpoint: str):
    import sys

    sys.path.insert(0, "/opt/eval/scripts")
    from control_eval import score

    return score(
        Path("/mnt/halo/data/decisions/e9/items_test_real.jsonl"), Path("/mnt/halo/checkpoints") / checkpoint, True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", nargs="+", help="output stem=checkpoint path relative to checkpoints/")
    args = parser.parse_args()
    out = ROOT / "build" / "controls"
    out.mkdir(exist_ok=True, parents=True)
    with modal.enable_output(), app.run(detach=True):
        for pair in args.pairs:
            name, checkpoint = pair.split("=", 1)
            if (out / f"{name}.json").exists():
                raise FileExistsError(name)
            call = evaluate.spawn(checkpoint)
            print(json.dumps({"name": name, "id": call.object_id, "checkpoint": checkpoint}), flush=True)
