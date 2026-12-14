"""Time the frozen model and both adapters sequentially on a single warmed H200."""

from __future__ import annotations

import json
from pathlib import Path

import modal
from modal_controls import ROOT, image

app = modal.App("loopwork-real-early-exit")
for src in ("scripts/game_graphs.py", "scripts/time_inkling.py", "src/loopwork/clm/early_exit.py"):
    image = image.add_local_file(ROOT / src, remote_path="/opt/eval/" + src)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": modal.Volume.from_name("halo-runs")},
    serialized=True,
    timeout=2650,
    max_containers=1,
    include_source=False,
)
def timing(graphs: bool = False):
    import subprocess
    import sys

    result = {}
    for name, checkpoint in (
        ("decision", "20261210-0736-e9-decision-lora-lr0.0003/e2e.pt"),
        ("elastic", "e2-mini-elastic-lora/checkpoint-300"),
        ("base", None),
    ):
        out = Path(f"/tmp/{name}.json")
        command = [
            sys.executable,
            "/opt/eval/scripts/game_graphs.py" if graphs else "/opt/eval/scripts/time_inkling.py",
            "/mnt/halo/data/decisions/e9",
            str(out),
            "--offline",
        ]
        if checkpoint:
            command += ["--checkpoint", f"/mnt/halo/checkpoints/{checkpoint}"]
        print(name, flush=True)
        subprocess.run(command, check=True)
        result[name] = json.loads(out.read_text())
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", action="store_true")
    args = parser.parse_args()
    with modal.enable_output(), app.run(detach=True):
        call = timing.spawn(args.graphs)
        print(call.object_id, flush=True)
