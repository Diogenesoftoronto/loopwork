"""Closed-loop navigation in Loopwork's supplied DOOM WASM. Requires Node 18+.

Use `with Doom(target=1, seconds=8) as game`, then `obs = game.observe()`.
Give the controller obs["prompt"] and obs["options"], and feed the zero-based
answer to `obs = game.step(action)` until obs["done"]. The engine advances
at 35 Hz even while waiting for the controller. The last key stays down.
With no pacing, step returns after at least one new engine tick. Supply hz=12
to cap the observation rate. realtime=False is for deterministic tests only.

The telemetry is privileged player pose plus a specified goal, without pixels,
pathfinding, future positions or collision hints. Goals are virtual coordinate
regions in the unmodified map. No game data or state is patched.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WASM = HERE.parent / "space/vendor/doom.wasm"
TARGETS = ((1056, -3024), (704, -3280), (1296, -3392))
RADIUS = 56
OPTIONS = ("Walk forward", "Turn left", "Turn right", "Walk backward")


class Doom:
    def __init__(self, target: int = 0, seconds: float = 8.0, realtime: bool = True, hz: float | None = None):
        if target not in range(len(TARGETS)):
            raise ValueError("Unknown E1M1 target")
        if not math.isfinite(seconds) or seconds < 1 / 35:
            raise ValueError("Episode must allow at least one 35 Hz tick")
        if hz is not None and not 0 < hz <= 35:
            raise ValueError("Use 0 < hz <= 35")
        self.target = target
        self.goal = TARGETS[target]
        self.initial = math.dist((1056, -3616), self.goal)
        self.config = dict(wasm=str(WASM), goal=self.goal, radius=RADIUS, seconds=seconds, realtime=realtime, hz=hz)
        self.process: subprocess.Popen[str] | None = None

    def __enter__(self) -> Doom:
        self.process = subprocess.Popen(
            ["node", str(HERE / "live_doom.cjs"), json.dumps(self.config)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        return self

    def __exit__(self, *args: object) -> None:
        if self.process is not None:
            with self.process:
                if self.process.stdin:
                    self.process.stdin.close()
            self.process = None

    def observe(self) -> dict:
        return self._exchange(None)

    def step(self, action: int) -> dict:
        if not isinstance(action, int) or action not in range(len(OPTIONS)):
            raise ValueError("Expected a zero-based index into options")
        return self._exchange(action)

    def _exchange(self, action: int | None) -> dict:
        proc = self.process
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("Open the DOOM engine using a with block")
        proc.stdin.write(json.dumps({"action": action}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"DOOM engine exited with code {proc.wait()}")
        state = json.loads(line)
        dx, dy = self.goal[0] - state["x"], self.goal[1] - state["y"]
        bearing = (math.degrees(math.atan2(dy, dx)) - state["yaw"] + 180) % 360 - 180
        angle = f"{abs(bearing):.0f} degrees to your {'left' if bearing > 0 else 'right'}"
        if abs(bearing) < 0.5:
            angle = "straight ahead"
        progress = self.initial - state["distance"]
        prompt = (
            f"DOOM E1M1 navigation. Reach a beacon within {RADIUS} map units. "
            f"It is {state['distance']:.0f} units away, {angle}. "
            "Turning changes your heading. Walking carries momentum.\n\nQUESTION: Which movement do you choose?\n"
        )
        return dict(
            state,
            target=self.target,
            goal=self.goal,
            radius=RADIUS,
            bearing=bearing,
            progress=progress,
            progress_fraction=progress / self.initial,
            prompt=prompt,
            options=list(OPTIONS),
        )


def steer(obs: dict) -> int:
    """Simple bearing-only feedback baseline. No map or collision information."""
    if abs(obs["bearing"]) < 15:
        return 0
    return 1 if obs["bearing"] > 0 else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=0, choices=range(len(TARGETS)))
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--hz", type=float)
    parser.add_argument("--policy", choices=("steer", "forward"), default="steer")
    args = parser.parse_args()
    with Doom(target=args.target, seconds=args.seconds, hz=args.hz) as game:
        obs = game.observe()
        print(json.dumps(obs), flush=True)
        while not obs["done"]:
            obs = game.step(steer(obs) if args.policy == "steer" else 0)
            print(json.dumps(obs), flush=True)
