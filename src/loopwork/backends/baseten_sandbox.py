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


def _script(ref: str, stages: str, quick: bool) -> str:
    repro = f"uv run --frozen loopwork reproduce --stages {shlex.quote(stages)}" + (" --quick" if quick else "")
    return " && ".join(
        [
            "set -euo pipefail",
            "export PATH=$HOME/.local/bin:$PATH",
            "command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git >/dev/null)",
            "command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh",
            "rm -rf /work && git clone -q " + REPO_URL + " /work",
            "cd /work && git checkout -q " + shlex.quote(ref),
            "git log -1 --format='checkout %H %s'",
            "uv sync --frozen --group torch-cpu",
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
    memory_mib: int = 32768,
    cpu: int = 8,
    timeout: timedelta = timedelta(hours=3),
    keep: bool = False,
) -> Path:
    """Run the reproduction in a fresh Baseten Sandbox; returns the local results directory."""
    from baseten.sandbox import (  # ty: ignore[import-not-found]  (`--group baseten`)
        SandboxClient,
        SandboxExpirationPolicyMaxAge,
        SandboxLifecycle,
    )

    env = {k: os.environ[k] for k in FORWARD_ENV if os.environ.get(k)}
    print(f"[sandbox] forwarding credentials: {sorted(env) or 'none'}", flush=True)
    name = f"loopwork-repro-{time.strftime('%Y%m%d-%H%M%S')}"
    client = SandboxClient()  # BASETEN_API_KEY from the environment
    client.create(
        name=name,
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
