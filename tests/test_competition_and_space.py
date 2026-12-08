"""Tests for `loopwork.competition` (`AGENTS.md` repo checks & sync) and `space/app.py`."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import threading
import urllib.request
from pathlib import Path

import pytest

from loopwork.competition import MAX_FILE_BYTES, check_halo_checkout, sync_into_halo_checkout

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_space_app():
    spec = importlib.util.spec_from_file_location("loopwork_space_app_test", REPO_ROOT / "space" / "app.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_mock_halo_repo(tmp_path: Path) -> Path:
    halo = tmp_path / "halo-private"
    halo.mkdir()
    subprocess.run(["git", "-C", str(halo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(halo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(halo), "config", "user.name", "Test"], check=True)
    subprocess.run(
        ["git", "-C", str(halo), "remote", "add", "origin", "git@github.com:user/halo-private.git"], check=True
    )
    subprocess.run(
        ["git", "-C", str(halo), "remote", "add", "halo", "https://github.com/whitecircle/halo.git"], check=True
    )
    (halo / "README.md").write_text("base\n")
    subprocess.run(["git", "-C", str(halo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(halo), "commit", "-q", "-m", "base"], check=True)
    base_sha = subprocess.run(
        ["git", "-C", str(halo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    comp = halo / "competition"
    comp.mkdir()
    (comp / "submission.yaml").write_text(f'base_commit: "{base_sha}"\nfinal_review: false\n')
    subprocess.run(["git", "-C", str(halo), "add", "competition/submission.yaml"], check=True)
    subprocess.run(["git", "-C", str(halo), "commit", "-q", "-m", "manifest"], check=True)
    return halo


def test_check_and_sync_real_workspace_into_mock_halo(tmp_path: Path) -> None:
    halo = _make_mock_halo_repo(tmp_path)
    rep = check_halo_checkout(halo)
    assert rep.ok, rep.problems
    assert rep.base_commit is not None and len(rep.base_commit) == 40

    n_files, total_bytes = sync_into_halo_checkout(REPO_ROOT, halo)
    assert n_files >= 35
    assert total_bytes < 15_000_000  # well below Halo's 100 MB budget
    synced = halo / "experiments" / "loopwork"
    assert (synced / "paper" / "proposal.pdf").is_file()
    assert (synced / "paper" / "main.typ").is_file()
    assert (synced / "space" / "index.html").is_file()
    assert (synced / "space" / "arena.js").is_file()
    assert (synced / "space" / "vendor" / "doom.wasm").is_file()
    assert (synced / "space" / "vendor" / "chess.min.js").is_file()


def test_sync_rejects_secrets_and_oversized_files(tmp_path: Path) -> None:
    halo = _make_mock_halo_repo(tmp_path)
    bad_src = tmp_path / "bad_src"
    (bad_src / "src").mkdir(parents=True)
    fake_tok = "hf_" + ("A" * 30)
    (bad_src / "src" / "leak.py").write_text(f'TOKEN = "{fake_tok}"\n')

    with pytest.raises(RuntimeError, match="potential secret token"):
        sync_into_halo_checkout(bad_src, halo)

    (bad_src / "src" / "leak.py").unlink()
    (bad_src / "src" / "huge.bin").write_bytes(b"x" * (MAX_FILE_BYTES + 10))
    with pytest.raises(RuntimeError, match="exceeds 10 MB"):
        sync_into_halo_checkout(bad_src, halo)


def test_space_live_clm_engine_and_http_endpoints() -> None:
    space_mod = _load_space_app()
    copied = space_mod.sync_space_assets()
    assert any(p.name == "proposal.pdf" for p in copied)

    engine = space_mod.LiveCLMEngine(device="cpu")
    res_k1 = engine.decide("incoming fast jab at close range", ["QUICK_JAB", "PARRY_COUNTER", "DASH_BACK"], passes=1)
    res_k3 = engine.decide("incoming fast jab at close range", ["QUICK_JAB", "PARRY_COUNTER", "DASH_BACK"], passes=3)
    assert res_k1["passes"] == 1 and res_k3["passes"] == 3
    assert abs(sum(res_k3["choice"].values()) - 1.0) < 1e-5
    assert 0.0 < res_k3["noul"] < 1.0
    assert 2.0 <= res_k3["score"] <= 10.0

    # Ephemeral one-request HTTP check (closed immediately, never left running)
    srv = space_mod.ThreadingHTTPServer(("127.0.0.1", 0), space_mod.make_handler(engine))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
            status_data = json.loads(resp.read().decode())
            assert status_data["ok"] is True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode()
            assert "Loopwork Nostalgia Arcade" in html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/vendor/doom.wasm", timeout=5) as resp:
            assert resp.headers.get("Content-Type") == "application/wasm"
            assert int(resp.headers.get("Content-Length", "0")) > 5_000_000
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)
