"""Run the existing E1M1 experiment beside a warmed Inkling worker.

    python scripts/colocated_doom.py --check
    python scripts/colocated_doom.py --arms base elastic decision --out build/serving/colocated

Only --arms starts a billed H200. The same private Halo container runs the
engine subprocess and inference for all requested arms, one at a time. The
only remote operation during play is the enclosing generator. Each completed
arm is saved immediately as doom-<arm>.json in the usual live report format.
Here roundtrip_ms times a local Python call, excluding network transport.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA_FILES = (
    "scripts/live_client.py",
    "scripts/live_games.py",
    "scripts/live_doom.py",
    "scripts/live_doom.cjs",
    "space/vendor/doom.wasm",
)


def check_node(path: Path) -> dict:
    """Require a self-contained Linux Node distribution that can execute this engine."""
    with path.open("rb") as source:
        header = source.read(20)
        if header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\x3e\x00":
            raise ValueError("Expected the Linux x86-64 Node executable")
        source.seek(0)
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    version = subprocess.check_output([path, "--version"], text=True).strip()
    if int(version.removeprefix("v").split(".")[0]) < 18:
        raise ValueError("Use Node 18 or newer")
    deps = subprocess.check_output(["ldd", path], text=True)
    allowed = {"libdl.so.2", "libstdc++.so.6", "libm.so.6", "libgcc_s.so.1", "libpthread.so.0", "libc.so.6"}
    if "not found" in deps or {line.split()[0] for line in deps.splitlines() if "=>" in line} - allowed:
        raise ValueError(f"Use a standalone Node build with standard Linux runtime dependencies only.\n{deps}")
    return {"node_version": version, "node_sha256": sha}


def check_local(node: Path) -> dict:
    info = check_node(node)
    for src in EXTRA_FILES:
        if not (ROOT / src).is_file():
            raise FileNotFoundError(ROOT / src)
    from live_games import experiment

    if not callable(experiment):
        raise TypeError("Expected the common live_games.experiment runner")
    # Boot the same engine locally and confirm a movement input actually changes its pose.
    env = dict(os.environ, PATH=f"{node.parent}:{os.environ['PATH']}")
    trace = subprocess.check_output(
        [sys.executable, "-B", ROOT / "scripts/live_doom.py", "--seconds", "0.2"],
        env=env,
        timeout=10,
        text=True,
    )
    first, last = (json.loads(trace.splitlines()[i]) for i in (0, -1))
    if not (first["frame"] == 0 and last["done"] and last["frame"] == 7 and last["progress"] > 0):
        raise ValueError("Failed the local E1M1 startup and movement check")
    return info


def colocated(arms: dict[str, str], expected: dict):
    """Stream a completed result per arm before allocating the next model."""
    import gc
    import tempfile
    import time

    import torch

    sys.path.insert(0, "/opt/eval/scripts")
    from inkling_service import SHAPE, Worker
    from live_games import experiment

    if SHAPE != 512:
        raise ValueError("Expected the same 512-token graph as the remote game run")
    # A read-only or noexec mount may not preserve the original executable bit.
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "node"
        shutil.copyfile("/opt/eval/runtime/node", binary)
        binary.chmod(0o700)
        with binary.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected["node_sha256"]:
                raise ValueError("Node runtime digest mismatch")
        version = subprocess.check_output([binary, "--version"], text=True).strip()
        if version != expected["node_version"]:
            raise ValueError("Node runtime version mismatch")
        os.environ["PATH"] = f"{directory}:{os.environ['PATH']}"
        for arm, checkpoint in arms.items():
            start = time.perf_counter_ns()
            worker = Worker(Path("/mnt/halo/checkpoints"), checkpoint, graphs=True)
            meta = worker.metadata()
            meta.update(arm=arm, transport="colocated", start_ms=(time.perf_counter_ns() - start) / 1e6, **expected)
            print("ready", meta, flush=True)
            rows = experiment(rpc=worker.choose, task="doom", arm=arm, graph=True)
            yield arm, meta, rows
            del rows, worker
            gc.collect()
            torch.cuda.empty_cache()


def launch(arms: list[str], output: Path, node: Path, info: dict) -> None:
    import modal
    from modal_live import CHECKPOINTS, image, save

    paths = {arm: output / f"doom-{arm}.json" for arm in arms}
    if len(paths) != len(arms) or any(path.exists() for path in paths.values()):
        raise FileExistsError(f"Duplicate or already recorded arm in {paths}")
    output.mkdir(parents=True, exist_ok=True)
    image = image.add_local_file(node, remote_path="/opt/eval/runtime/node")
    for src in EXTRA_FILES:
        image = image.add_local_file(ROOT / src, remote_path="/opt/eval/" + src)
    app = modal.App("loopwork-colocated-doom")
    run = app.function(
        image=image,
        gpu="H200",
        volumes={"/mnt/halo": modal.Volume.from_name("halo-runs")},
        cpu=4,
        memory=98304,
        max_containers=1,
        timeout=1800,
        serialized=True,
        is_generator=True,
        include_source=False,
    )(colocated)
    checkpoints = {arm: CHECKPOINTS[arm] for arm in arms}
    with modal.enable_output(), app.run():
        for arm, meta, rows in run.remote_gen(checkpoints, info):
            save(paths.pop(arm), meta, rows)
    if paths:
        raise RuntimeError(f"Missing results for {list(paths)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Run local checks only. Does not import Modal.")
    mode.add_argument("--arms", nargs="+", choices=("base", "elastic", "decision", "fixed", "sampled"))
    parser.add_argument("--out", type=Path, default=ROOT / "build/serving/colocated")
    parser.add_argument("--node", type=Path, default=shutil.which("node"))
    args = parser.parse_args()
    if not args.node:
        parser.error("Provide a standalone Linux x86-64 Node binary via --node")
    runtime = args.node.resolve(strict=True)
    info = check_local(runtime)
    print("Local E1M1 runtime verified", info, flush=True)
    if args.arms:
        launch(args.arms, args.out, runtime, info)
