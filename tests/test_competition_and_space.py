"""Tests for `loopwork.competition` (`AGENTS.md` repo checks & sync) and `space/app.py`."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import threading
import urllib.request
from pathlib import Path

import pytest
import yaml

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
    # Space media kit (720p previews, Quake cuts, DOOM wasm) is ~32 MB of this; keep >= 5 MB headroom under the
    # 50 MB competition cap.
    assert total_bytes < 45_000_000
    synced = halo / "experiments" / "loopwork"
    assert (synced / "paper" / "proposal.pdf").is_file()
    assert (synced / "paper" / "paper.pdf").is_file()
    assert (synced / "paper" / "order_eval.json").is_file()
    assert (synced / "scripts" / "eval_inkling.py").is_file()
    assert not (synced / "data").exists()
    assert not (synced / "runs").exists()
    assert not list(synced.rglob("*.safetensors"))
    assert (synced / "paper" / "main.typ").is_file()
    assert (synced / "space" / "index.html").is_file()
    assert (synced / "space" / "arena.js").is_file()
    assert (synced / "space" / "vendor" / "doom.wasm").is_file()
    assert (synced / "space" / "vendor" / "quake3" / "ioquake3.js").is_file()
    assert (synced / "space" / "vendor" / "quake3" / "index.html").is_file()
    assert (synced / "space" / "vendor" / "chess.min.js").is_file()
    assert (synced / "space" / "vendor" / "underrun" / "index.html").is_file()
    assert (synced / "space" / "assets" / "ood_itch_benchmark.json").is_file()
    assert (synced / "scripts" / "halo_rerun.py").is_file()
    # Manifest drafts land at the Halo root and keep the base_commit setup.sh wrote.
    manifest = (halo / "competition" / "submission.yaml").read_text()
    assert f'base_commit: "{rep.base_commit}"' in manifest
    details = yaml.safe_load(manifest)
    assert details["finetune"]["eval_command"] == "python experiments/loopwork/scripts/eval_inkling.py"
    for item in details["artifacts"]:
        assert (halo / item).exists()
    assert (halo / "competition" / "SUBMISSION.md").is_file()
    assert check_halo_checkout(halo).ok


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
            assert "Looping, Fast and Slow" in html
            assert "Quake III Arena" in html
            assert 'id="panel-media"' in html
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/providers", timeout=5) as resp:
            p_data = json.loads(resp.read().decode())
            assert p_data["ok"] is True
            pids = {p["id"] for p in p_data["providers"]}
            assert {"loopwork-auto", "subq-snap", "typesafe-jev", "baseten-mammoth-27b"}.issubset(pids)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/assets/manifest.json", timeout=5) as resp:
            mf_data = json.loads(resp.read().decode())
            assert isinstance(mf_data, list)
        req_s1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/systemone",
            data=json.dumps(
                {
                    "model": "inkling-loopwork-auto",
                    "state": "QUAKE_DM4 SELF_HP=LOW ENEMY_AIM=RAILGUN LOS=OPEN",
                    "questions": {
                        "move": {"type": "choice", "criteria": {"COVER": "hide pillar", "RUSH": "rush open"}},
                        "safe": {"type": "noul", "instructions": "Safe in open LOS?"},
                        "risk": {"type": "score", "criteria": ["low", "medium", "critical"]},
                    },
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_s1, timeout=5) as resp:
            s1_out = json.loads(resp.read().decode())
            assert "move" in s1_out["answers"] and "safe" in s1_out["answers"] and "risk" in s1_out["answers"]
            assert 0.0 <= s1_out["answers"]["safe"]["noul"] <= 1.0
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/vendor/doom.wasm", timeout=5) as resp:
            assert resp.headers.get("Content-Type") == "application/wasm"
            assert int(resp.headers.get("Content-Length", "0")) > 5_000_000
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)
