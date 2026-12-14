"""Exercise real E1M1 keyboard inputs in the vendored WASM without network access."""

import importlib.util
import shutil
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("live_doom", ROOT / "scripts/live_doom.py")
assert spec is not None and spec.loader is not None
doom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doom)
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is required to run the DOOM engine")


@pytest.mark.parametrize("target", range(3))
def test_steering_reaches_goal(target: int) -> None:
    with doom.Doom(target=target, seconds=5, realtime=False, hz=12) as game:
        obs = game.observe()
        assert (obs["x"], obs["y"], obs["yaw"], obs["progress"]) == (1056, -3616, 90, 0)
        assert len(obs["options"]) == 4 and obs["applied_frame"] is None
        while not obs["done"]:
            frame = obs["frame"]
            action = doom.steer(obs)
            obs = game.step(action)
            assert obs["frame"] > frame
            assert obs["applied_frame"] == frame + 1 and obs["action"] == action
            assert obs["game_s"] == obs["frame"] / 35
        assert obs["success"] and obs["distance"] <= doom.RADIUS
        assert obs["progress"] > 0


def test_forward_only_misses_side_goal() -> None:
    with doom.Doom(target=1, seconds=5, realtime=False, hz=12) as game:
        obs = game.observe()
        with pytest.raises(ValueError, match="zero-based"):
            game.step(-1)
        for _ in range(60):
            obs = game.step(0)
        assert obs["done"] and not obs["success"]
        assert obs["frame"] == 5 * 35
        assert obs["y"] > -3616 and obs["yaw"] == 90
        assert game.step(1)["expired"]


def test_realtime_advances_while_waiting_and_rejects_late_action() -> None:
    with doom.Doom(target=0, seconds=0.4) as game:
        start = game.observe()
        prev = game.step(0)
        assert prev["y"] > start["y"]
        time.sleep(0.42)
        last = game.step(1)
        assert last["frame"] == 14 and last["y"] > prev["y"]
        assert last["elapsed_s"] >= 0.4 and last["dt_s"] >= 0.4
        assert last["expired"] and last["action"] is None and last["yaw"] == 90
