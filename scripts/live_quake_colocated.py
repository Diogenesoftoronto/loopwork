"""Compare local ioquake3 navigation with a controller in the same private H200 container.

    python scripts/live_quake_colocated.py --check
    python scripts/live_quake_colocated.py --arms base elastic decision

Only --arms uploads the runtime and starts a billed job. Both modes first test
real movement offline in an empty Linux namespace using bubblewrap. Packaging
targets the Linux x86-64 ioquake3 and Mesa/SDL2 compatibility stack used by
live_quake.py on the experiment host. No game assets are in the repository.
The private runtime mount contains the existing demo, native game modules,
engine and its Linux shared libraries. Never publish that runtime. Only JSON
measurements return to the client. No image layers or deployments are created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO_SHA = "e77abad2466f45a0a7ea018445528f9b95a0fe7789fa1abc1a7718bbf0754b08"
EXTRA_FILES = ("live_client.py", "live_games.py", "live_quake.py", "live_quake_colocated.py")
LOADER = "ld-linux-x86-64.so.2"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_files() -> dict[str, Path]:
    """Resolve explicit binaries and ELF dependencies. No directory scans or game profiles."""
    from live_quake import engine_paths

    binary, data = engine_paths()
    renderer = "renderer_opengl1_x86_64.so"
    files = {"ioquake3": binary, renderer: binary.with_name(renderer)}
    for module in ("qagame", "cgame", "ui"):
        name = f"demoq3/{module}x86_64.so"
        files[name] = data / name
    # SDL and GLVND open these with dlopen(). ldd only finds their transitive dependencies.
    for name in ("libSDL3.so.0", "libEGL.so.1", "libGL.so.1", "libEGL_mesa.so.0", LOADER):
        files[name] = Path("/lib64") / name
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    result = subprocess.check_output(["ldd", *files.values()], text=True, env={"PATH": os.defpath, "LC_ALL": "C"})
    for line in result.splitlines():
        if " => " not in line:
            continue
        name, source = line.strip().split(" => ")
        path = Path(source.split()[0]).resolve()
        if path.parent not in (Path("/lib64").resolve(), Path("/usr/lib64")) or not path.is_file():
            raise ValueError(f"Unresolved or non-system dependency {name}")
        files[name] = path
    files["mesa.json"] = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    files["demoq3/pak0.pk3"] = data / "demoq3/pak0.pk3"
    if digest(files["demoq3/pak0.pk3"]) != DEMO_SHA:
        raise ValueError("Expected the local Q3 demo pack used in the original run")
    return files


def bundle(archive: Path) -> dict:
    files = runtime_files()
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1, strict_timestamps=False) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
    return {
        "ioquake3_sha256": digest(files["ioquake3"]),
        "demo_sha256": DEMO_SHA,
        "runtime_sha256": digest(archive),
        "runtime_bytes": archive.stat().st_size,
    }


def unpack(archive: Path, dest: Path, expected: dict, *, isolate: bool) -> dict[str, str]:
    if digest(archive) != expected["runtime_sha256"]:
        raise ValueError("Unexpected private runtime archive")
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)
    if (
        digest(dest / "demoq3/pak0.pk3") != expected["demo_sha256"]
        or digest(dest / "ioquake3") != expected["ioquake3_sha256"]
    ):
        raise ValueError("Unexpected engine or game data")
    for binary in (LOADER, "ioquake3"):
        (dest / binary).chmod(0o700)
    # Only the child process uses this loader. Leave Torch and CUDA's libraries untouched.
    command = ""
    if isolate:
        if not shutil.which("bwrap"):
            raise RuntimeError("The network-free dependency check requires bubblewrap")
        command = (
            'bwrap --unshare-net --die-with-parent --ro-bind "$R" "$R" --bind "$PWD" "$PWD" '
            '--proc /proc --dev /dev --dir /tmp --chdir "$PWD" -- '
        )
    launcher = dest / "launch"
    launcher.write_text(
        "#!/bin/sh\nset -eu\n"
        "R=${0%/*}\n"
        "unset LD_PRELOAD LD_LIBRARY_PATH\n"
        'export __EGL_VENDOR_LIBRARY_FILENAMES="$R/mesa.json" LIBGL_DRIVERS_PATH="$R" GALLIUM_DRIVER=llvmpipe\n'
        'export HOME="$PWD"\n'
        f'exec {command}"$R/{LOADER}" --inhibit-cache --library-path "$R" "$R/ioquake3" "$@"\n'
    )
    launcher.chmod(0o700)
    return {"IOQUAKE3_BIN": str(launcher), "LOOPWORK_Q3_DATA": str(dest)}


def smoke(env: dict[str, str]) -> None:
    trace = subprocess.check_output(
        [
            sys.executable,
            "-B",
            Path(__file__).with_name("live_quake.py"),
            "--target",
            "1",
            "--seconds",
            "5",
            "--hz",
            "12",
        ],
        env={**os.environ, **env},
        timeout=30,
        text=True,
    )
    first, last = (json.loads(trace.splitlines()[i]) for i in (0, -1))
    if first["sample"] or not last["success"] or last["progress"] < 400 or last["yaw"] == first["yaw"]:
        raise RuntimeError("Q3DM1 runtime did not complete a turn and waypoint approach")


def colocated(arms: dict[str, str], expected: dict):
    import gc
    import time

    import torch

    sys.path.insert(0, "/opt/eval/scripts")
    from inkling_service import SHAPE, Worker
    from live_games import experiment
    from live_quake_colocated import smoke, unpack

    if SHAPE != 512:
        raise ValueError("Expected the original 512-token graph")
    with tempfile.TemporaryDirectory() as directory:
        env = unpack(Path("/opt/eval/runtime/quake.zip"), Path(directory), expected, isolate=False)
        smoke(env)
        os.environ.update(env)
        for arm, checkpoint in arms.items():
            start = time.perf_counter_ns()
            worker = Worker(Path("/mnt/halo/checkpoints"), checkpoint, graphs=True)
            meta = worker.metadata()
            meta.update(arm=arm, transport="colocated", start_ms=(time.perf_counter_ns() - start) / 1e6, **expected)
            print("ready", meta, flush=True)
            rows = experiment(rpc=worker.choose, task="quake", arm=arm, graph=True)
            yield arm, meta, rows
            del rows, worker
            gc.collect()
            torch.cuda.empty_cache()


def launch(arms: list[str], output: Path, archive: Path, info: dict) -> None:
    import modal
    from modal_live import CHECKPOINTS, image, save

    paths = {arm: output / f"quake-{arm}.json" for arm in arms}
    if len(paths) != len(arms) or any(path.exists() for path in paths.values()):
        raise FileExistsError(f"Duplicate or already recorded arm in {paths}")
    output.mkdir(parents=True, exist_ok=True)
    image = image.add_local_file(archive, remote_path="/opt/eval/runtime/quake.zip")
    for src in EXTRA_FILES:
        image = image.add_local_file(ROOT / "scripts" / src, remote_path="/opt/eval/scripts/" + src)
    app = modal.App("loopwork-colocated-quake")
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
    mode.add_argument("--check", action="store_true", help="Offline package and movement test only")
    mode.add_argument("--arms", nargs="+", choices=("base", "elastic", "decision", "fixed", "sampled"))
    parser.add_argument("--out", type=Path, default=ROOT / "build/serving/colocated")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        zip_path = Path(work) / "quake.zip"
        info = bundle(zip_path)
        smoke(unpack(zip_path, Path(work) / "run", info, isolate=True))
        print("Offline Q3DM1 runtime verified", info, flush=True)
        if args.arms:
            launch(args.arms, args.out, zip_path, info)
