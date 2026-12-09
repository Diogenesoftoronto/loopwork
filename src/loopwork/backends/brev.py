"""NVIDIA Brev backend: run unmodified Halo 1.3.0 container jobs on Brev GPUs via the `brev` CLI.

Every Halo GPU job runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` as shipped:
no image rebuild, no `pip install`, and no edits to Halo's source. Loopwork's `src/`, `scripts/`,
and `configs/` are synced into `/tmp/loopwork` and loaded via `PYTHONPATH`.

Requires the `brev` CLI to be installed and logged in (`brev login`).
"""

from __future__ import annotations

import io
import os
import shlex
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

HALO_TAG = "1.3.0"
HALO_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}"
REMOTE_ROOT = "/tmp/loopwork"
REMOTE_RUNS = f"{REMOTE_ROOT}/runs"
REMOTE_HF = f"{REMOTE_ROOT}/hf"

#: Default fallback chains by GPU family (cheapest first on Brev).
DEFAULT_TYPES: dict[str, tuple[str, ...]] = {
    "H100": (
        "hyperstack_H100",
        "massedcompute_H100",
        "scaleway_H100",
        "gpu_1x_h100_pcie",
        "gpu-h100-sxm.1gpu-16vcpu-200gb",
    ),
    "H200": ("gpu-h200-sxm.1gpu-16vcpu-200gb",),
    "L40S": ("massedcompute_L40S", "l40s-48gb.1x", "gpu-l40s-a.1gpu-8vcpu-32gb"),
    "A100": ("massedcompute_A100_80G", "hyperstack_A100_80G", "a100-80gb.1x"),
}

#: Approximate $/GPU-hr for metadata accounting (cheapest default per family).
GPU_PRICE: dict[str, float] = {"H100": 3.24, "H200": 6.48, "L40S": 1.18, "A100": 1.68}

SYNC_DIRS = ("src", "scripts", "configs")
FORWARD_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "BASETEN_API_KEY", "CLM_BASE_URL", "CLM_API_KEY")


def _run(cmd: Sequence[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, text=True, capture_output=capture)


def build_create_cmd(
    name: str,
    *,
    gpu: str = "H100",
    instance_types: Sequence[str] | None = None,
    image: str | None = HALO_IMAGE,
    mode: str = "container",
    timeout_s: int = 600,
    dry_run: bool = False,
) -> list[str]:
    """Build the `brev create` command line."""
    cmd = ["brev", "create", name, "--mode", mode, "--timeout", str(timeout_s)]
    if mode == "container" and image:
        cmd.extend(["--container-image", image])
    types = tuple(instance_types) if instance_types else DEFAULT_TYPES.get(gpu.upper(), ())
    if types:
        cmd.extend(["--type", ",".join(types)])
    else:
        cmd.extend(["--gpu-name", gpu])
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def create_instance(
    name: str,
    *,
    gpu: str = "H100",
    instance_types: Sequence[str] | None = None,
    image: str | None = HALO_IMAGE,
    mode: str = "container",
    timeout_s: int = 600,
    dry_run: bool = False,
) -> str:
    """Provision a Brev instance and return its name."""
    cmd = build_create_cmd(
        name,
        gpu=gpu,
        instance_types=instance_types,
        image=image,
        mode=mode,
        timeout_s=timeout_s,
        dry_run=dry_run,
    )
    _run(cmd)
    if not dry_run:
        _run(["brev", "refresh"])
    return name


def delete_instance(name: str) -> None:
    """Delete a Brev instance to stop billing."""
    _run(["brev", "delete", name])


def _pack_code(repo_root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in SYNC_DIRS:
            src = repo_root / rel
            if not src.exists():
                continue
            for p in sorted(src.rglob("*")):
                if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
                    continue
                tar.add(p, arcname=p.relative_to(repo_root).as_posix(), recursive=False)
    return buf.getvalue()


def sync_code(name: str, repo_root: Path = Path(".")) -> None:
    """Copy Loopwork's `src/`, `scripts/`, and `configs/` into `/tmp/loopwork` on the instance."""
    blob = _pack_code(repo_root.resolve())
    with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as tmp:
        tmp.write(blob)
        tmp_path = Path(tmp.name)
    try:
        _run(["brev", "copy", str(tmp_path), f"{name}:/tmp/loopwork_src.tgz"])
    finally:
        tmp_path.unlink(missing_ok=True)
    unpack = (
        f"mkdir -p {REMOTE_ROOT} {REMOTE_RUNS} {REMOTE_HF} && "
        f"tar xzf /tmp/loopwork_src.tgz -C {REMOTE_ROOT} && "
        f"rm -f /tmp/loopwork_src.tgz"
    )
    _run(["brev", "exec", name, unpack])


def build_remote_env(gpu: str = "H100", extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment variables injected into `brev exec` calls inside the Halo container."""
    env: dict[str, str] = {
        "PYTHONPATH": f"{REMOTE_ROOT}/src:/workspace",
        "LOOPWORK_OUT": REMOTE_RUNS,
        "LOOPWORK_HOST": f"brev-{gpu.upper()}",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": REMOTE_HF,
        "HF_DATASETS_CACHE": f"{REMOTE_HF}/datasets",
        "HALO_IN_CONTAINER": "1",
    }
    for key in FORWARD_ENV:
        if val := os.environ.get(key):
            env[key] = val
    if extra:
        env.update(extra)
    return env


def exec_remote(
    name: str,
    command: str,
    *,
    gpu: str = "H100",
    extra_env: Mapping[str, str] | None = None,
    host: bool = False,
) -> None:
    """Run a shell command inside the Brev instance with Loopwork's environment."""
    env = build_remote_env(gpu=gpu, extra=extra_env)
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    wrapped = f"export {exports} && cd {REMOTE_ROOT} && {command}"
    cmd = ["brev", "exec", name]
    if host:
        cmd.append("--host")
    cmd.append(wrapped)
    _run(cmd)


def run_remote_job(
    name: str,
    job: str,
    *args: str,
    gpu: str = "H100",
    extra_env: Mapping[str, str] | None = None,
) -> None:
    """Execute `python3 -m loopwork.remote <job> [args...]` on a Brev instance."""
    quoted = " ".join(shlex.quote(a) for a in (job, *args))
    exec_remote(name, f"python3 -m loopwork.remote {quoted}", gpu=gpu, extra_env=extra_env)


def pull_runs(name: str, dest: Path = Path("runs")) -> int:
    """Tar `/tmp/loopwork/runs` on the instance, copy it locally, and extract into `dest`."""
    _run(["brev", "exec", name, f"mkdir -p {REMOTE_RUNS} && tar czf /tmp/loopwork_runs.tgz -C {REMOTE_RUNS} ."])
    with tempfile.NamedTemporaryFile(suffix=".tgz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        _run(["brev", "copy", f"{name}:/tmp/loopwork_runs.tgz", str(tmp_path)])
        dest.mkdir(parents=True, exist_ok=True)
        count = 0
        with tarfile.open(tmp_path, mode="r:gz") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            count = len(members)
            tar.extractall(dest, filter="data")
        return count
    finally:
        tmp_path.unlink(missing_ok=True)


def run_ephemeral_job(
    job: str,
    *args: str,
    instance: str | None = None,
    gpu: str = "H100",
    instance_types: Sequence[str] | None = None,
    keep: bool = False,
    dest: Path = Path("runs"),
    repo_root: Path = Path("."),
) -> tuple[str, int]:
    """Run a Loopwork remote job on a Brev instance (existing or newly created) and pull results.

    Returns `(instance_name, synced_file_count)`.
    """
    created = instance is None
    name = instance or f"loopwork-{gpu.lower()}-{time.strftime('%m%d-%H%M%S')}"
    if created:
        create_instance(name, gpu=gpu, instance_types=instance_types)
    try:
        sync_code(name, repo_root=repo_root)
        run_remote_job(name, job, *args, gpu=gpu)
        n_files = pull_runs(name, dest=dest)
        return name, n_files
    finally:
        if created and not keep:
            delete_instance(name)
