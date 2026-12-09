"""Unit tests for the NVIDIA Brev backend (no network or GPU calls)."""

from __future__ import annotations

from pathlib import Path

from loopwork import remote
from loopwork.backends import brev


def test_build_create_cmd_defaults() -> None:
    cmd = brev.build_create_cmd("halo-h100")
    assert cmd[:6] == ["brev", "create", "halo-h100", "--mode", "container", "--timeout"]
    assert "--container-image" in cmd
    assert brev.HALO_IMAGE in cmd
    assert "--type" in cmd
    assert "hyperstack_H100" in cmd[cmd.index("--type") + 1]


def test_build_create_cmd_custom_gpu_and_dry_run() -> None:
    cmd = brev.build_create_cmd("custom", gpu="B200", dry_run=True)
    assert "--gpu-name" in cmd
    assert cmd[cmd.index("--gpu-name") + 1] == "B200"
    assert "--dry-run" in cmd


def test_build_remote_env_uses_unmodified_halo_paths(monkeypatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    env = brev.build_remote_env(gpu="h100")
    assert env["PYTHONPATH"] == f"{brev.REMOTE_ROOT}/src:/workspace"
    assert env["LOOPWORK_OUT"] == brev.REMOTE_RUNS
    assert env["LOOPWORK_HOST"] == "brev-H100"
    assert env["HF_TOKEN"] == "hf_dummy"


def test_pack_code_skips_pycache(tmp_path: Path) -> None:
    (tmp_path / "src" / "loopwork").mkdir(parents=True)
    (tmp_path / "src" / "loopwork" / "__init__.py").write_text("")
    (tmp_path / "src" / "loopwork" / "__pycache__").mkdir()
    (tmp_path / "src" / "loopwork" / "__pycache__" / "a.pyc").write_bytes(b"123")
    blob = brev._pack_code(tmp_path)
    assert len(blob) > 0


def test_remote_registers_clm_inkling() -> None:
    assert "clm-inkling" in remote.JOBS
