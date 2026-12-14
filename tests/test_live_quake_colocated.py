"""Private runtime packaging tests. No game files, paid calls or network needed."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("live_quake_colocated", ROOT / "scripts/live_quake_colocated.py")
assert spec is not None and spec.loader is not None
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def test_runtime_includes_only_named_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sources = {}
    for name in ("demoq3/pak0.pk3", "ioquake3", helper.LOADER):
        sources[name] = tmp_path / name
        sources[name].parent.mkdir(exist_ok=True)
        sources[name].write_text(f"stub for {name}")
    (tmp_path / "demoq3/player.cfg").write_text("must stay local")
    monkeypatch.setattr(helper, "runtime_files", lambda: sources)
    monkeypatch.setattr(helper, "DEMO_SHA", helper.digest(sources["demoq3/pak0.pk3"]))
    archive = tmp_path / "trial.zip"
    info = helper.bundle(archive)
    with zipfile.ZipFile(archive) as packaged:
        assert set(packaged.namelist()) == set(sources)
    dest = tmp_path / "worker"
    env = helper.unpack(archive, dest, info, isolate=False)
    assert env["LOOPWORK_Q3_DATA"] == str(dest)
    assert (dest / "launch").stat().st_mode & 0o100
    assert (dest / helper.LOADER).stat().st_mode & 0o100
    assert "bwrap" not in (dest / "launch").read_text()
    with pytest.raises(ValueError, match="game data"):
        helper.unpack(archive, dest, dict(info, demo_sha256="wrong"), isolate=False)
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="archive"):
        helper.unpack(archive, dest, info, isolate=False)
