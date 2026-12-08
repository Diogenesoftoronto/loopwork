"""Reproduce from a clean checkout on a machine that is not ours: a Baseten Sandbox.

`loopwork baseten sandbox-reproduce` creates a CPU sandbox, clones the public repo at a git ref,
syncs the CPU torch build with the committed lockfile, runs `loopwork reproduce` for the chosen
stages, then copies back `runs/` and the Space benchmark JSON and deletes the sandbox.

Sandboxes are CPU-only, which suits the API stages (e6/e7 call Baseten Model APIs, Cloudflare
Workers AI and a CLM-8B server; the Loopwork model is CPU-sized) and a `--quick` smoke of e0/e3/e5.
Full-scale GPU stages belong on Modal (`loopwork reproduce --on modal`).

Provider credentials are read from this machine's environment and passed to the sandbox process
as environment variables only; they are never written to the sandbox filesystem or printed.
"""

from __future__ import annotations

import importlib
import io
import os
import shlex
import tarfile
import time
from datetime import timedelta
from pathlib import Path

REPO_URL = "https://github.com/Diogenesoftoronto/loopwork.git"
#: Environment variables forwarded to the sandbox when set locally (names only are ever logged).
FORWARD_ENV = (
    "BASETEN_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLM_BASE_URL",
    "CLM_API_KEY",
    "TYPESAFE_API_KEY",
    "SUBQ_API_KEY",
)
RESULT_PATHS = ("runs", "space/assets/decision_benchmark.json", "space/assets/ood_itch_benchmark.json")


# Baseten's library "Python App" image: Debian slim + Python 3.12 + git + pip. The default base image is
# Alpine (musl), for which PyTorch publishes no wheels.
IMAGE = "baseten/py-app:latest"
UV_VERSION = "0.13.5"


def _script(ref: str, stages: str, quick: bool) -> str:
    # The sandbox's root filesystem lives in its 4 GiB of RAM, so install only what the stages import:
    # core deps + CPU torch (+ the dev group for matplotlib/typst when figures are rebuilt), no uv cache.
    groups = "--no-default-groups --group torch-cpu" + (" --group dev" if "figures" in stages.split(",") else "")
    repro = f"uv run --frozen --no-sync loopwork reproduce --stages {shlex.quote(stages)}" + (
        " --quick" if quick else ""
    )
    return " && ".join(
        [
            "set -euo pipefail",
            "export PATH=$HOME/.local/bin:$PATH UV_NO_CACHE=1",
            f"(command -v uv >/dev/null || python3 -m pip install -q --user --break-system-packages uv=={UV_VERSION})",
            "rm -rf /work && git clone -q --filter=blob:none " + REPO_URL + " /work",
            "cd /work && git checkout -q " + shlex.quote(ref),
            "git log -1 --format='checkout %H %s'",
            f"uv sync --frozen -q {groups}",
            "rm -rf runs && mkdir runs",
            repro,
            "tar czf /tmp/results.tgz " + " ".join(RESULT_PATHS),
        ]
    )


def sandbox_reproduce(
    *,
    ref: str,
    stages: str,
    quick: bool,
    dest: Path,
    memory_mib: int = 4096,  # default per-account cap on Baseten Sandboxes
    cpu: int = 2,
    timeout: timedelta = timedelta(hours=3),
    keep: bool = False,
) -> Path:
    """Run the reproduction in a fresh Baseten Sandbox; returns the local results directory."""
    # Optional dependency (`uv run --group baseten ...`); imported dynamically so type checks pass with or without it.
    sdk = importlib.import_module("baseten.sandbox")
    SandboxClient, SandboxExpirationPolicyMaxAge, SandboxLifecycle = (
        sdk.SandboxClient,
        sdk.SandboxExpirationPolicyMaxAge,
        sdk.SandboxLifecycle,
    )

    env = {k: os.environ[k] for k in FORWARD_ENV if os.environ.get(k)}
    print(f"[sandbox] forwarding credentials: {sorted(env) or 'none'}", flush=True)
    name = f"loopwork-repro-{time.strftime('%Y%m%d-%H%M%S')}"
    api_key = os.environ.get("BASETEN_API_KEY")
    if not api_key:
        raise SystemExit("BASETEN_API_KEY is not set")
    client = SandboxClient(api_key=api_key)
    client.create(
        name=name,
        image=IMAGE,
        memory=memory_mib,
        cpu=cpu,
        labels={"project": "loopwork", "purpose": "reproduce"},
        lifecycle=SandboxLifecycle(expiration_policies=[SandboxExpirationPolicyMaxAge(after=timeout)]),
    )
    try:
        box = client.get(name=name)
        print(f"[sandbox] {name} ready; cloning {REPO_URL}@{ref}", flush=True)
        box.process.exec(
            command=f"bash -lc {shlex.quote(_script(ref, stages, quick))}",
            name="reproduce",
            env=env,
            keep_alive=True,
            timeout=timeout,  # with keep_alive the SDK otherwise kills the process after 600 s
            wait_for_completion=False,
        )
        info = box.process.wait(identifier="reproduce", timeout=timeout)
        logs = box.process.logs(identifier="reproduce")
        print(str(logs.logs or f"{logs.stdout}\n{logs.stderr}")[-6000:], flush=True)
        if info.exit_code != 0:
            raise RuntimeError(f"sandbox reproduction failed (status {info.status}, exit code {info.exit_code})")
        blob = box.fs.read_bytes(path="/tmp/results.tgz")
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            tar.extractall(dest, filter="data")
        print(f"[sandbox] results ({len(blob) / 1e6:.1f} MB) in {dest}", flush=True)
        return dest
    finally:
        if not keep:
            client.delete(name=name)
            print(f"[sandbox] deleted {name}", flush=True)
