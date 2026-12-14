"""Navigation controls for Q3DM1. Native runs use the local demo only when present."""

import importlib.util
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("live_quake", ROOT / "scripts/live_quake.py")
assert spec is not None and spec.loader is not None
quake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quake)


@pytest.fixture
def engine():
    try:
        quake.engine_paths()
    except FileNotFoundError as error:
        pytest.skip(str(error))
    return quake.Quake


def test_live_navigation_contract():
    assert list(map(quake.steer, ({"bearing": a} for a in (0, 30, -30)))) == [0, 1, 2]
    for args in ({"target": 3}, {"seconds": 0}, {"hz": -1}, {"realtime": False}):
        with pytest.raises(ValueError):
            quake.Quake(**args)
    game = quake.Quake()
    with pytest.raises(RuntimeError):
        game.observe()
    with pytest.raises(ValueError, match="zero-based"):
        game.step(4)


@pytest.mark.parametrize("target", range(3))
def test_steering_reaches_all_waypoints(engine, target):
    with engine(target=target, seconds=5, hz=12) as game:
        initial = obs = game.observe()
        assert obs["x"] == 656 and abs(obs["y"] - 1906) <= 20 and obs["yaw"] == 90
        assert obs["progress"] == 0 and obs["action"] is None and obs["sample"] == 0
        assert len(obs["options"]) == 4 and obs["prompt"].endswith("\n")
        assert quake.steer(obs) == target
        while not obs["done"]:
            action = quake.steer(obs)
            previous = obs
            obs = game.step(action)
            assert obs["sample"] > previous["sample"] and obs["game_s"] > previous["game_s"]
            assert obs["elapsed_s"] >= obs["game_s"]
            if not obs["expired"]:
                assert obs["action"] == action and obs["applied_s"] >= previous["elapsed_s"]
            if not obs["done"]:
                assert obs["game_s"] >= previous["elapsed_s"] + 1 / 12
        assert obs["success"] and obs["distance"] <= quake.RADIUS
        assert obs["progress"] == pytest.approx(initial["distance"] - obs["distance"])
        assert game.step(0)["expired"]
    assert game.proc is None and not Path(game.home.name).exists()


def test_movement_continues_during_inference_and_late_input_expires(engine):
    with engine(target=1, seconds=0.6, hz=12) as game:
        initial = game.observe()
        prev = game.step(0)
        time.sleep(0.65)
        last = game.step(1)
        assert last["done"] and not last["success"]
        assert last["expired"] and last["action"] is None and last["applied_s"] is None
        assert last["yaw"] == initial["yaw"] and last["y"] > prev["y"]
        assert last["sample"] > prev["sample"]
        assert last["game_s"] <= 0.6 <= last["elapsed_s"]
        assert game.step(2)["y"] == last["y"]
