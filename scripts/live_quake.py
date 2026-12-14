"""Run a movement-only waypoint trial in native ioquake3 on the local Q3DM1 demo.

Requires the user's Linux ioquake3 executable (IOQUAKE3_BIN), SDL offscreen
support, and a demo installation (LOOPWORK_Q3_DATA) containing demoq3/pak0.pk3
and the matching ioquake3 native game modules. No assets are downloaded.
One local player, no other clients. The game keeps moving while a prediction is
in flight. Only the initial spawn uses setviewpos. Subsequent poses come from
the engine's viewpos command, in integer map units and degrees.

The goal is a virtual circle in the floor plane. A player reaching it at any
sample before the deadline succeeds. The camera is sampled continuously, even
when the controller is waiting. Timestamps use a monotonic host clock. The
engine does not report frame numbers through viewpos.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = Path.home() / ".local/share/flatpak/app/org.ioquake3.ioquake3/current/active/files/games/quake3/ioquake3"
TARGETS = ((656, 2300), (320, 2280), (992, 2280))
RADIUS = 56
OPTIONS = ("Walk forward", "Turn left", "Turn right", "Walk backward")
KEYS = ("forward", "left", "right", "back")
POSE = re.compile(r"\(\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\)\s*:\s*(-?\d+)")


def engine_paths() -> tuple[Path, Path]:
    binary = Path(os.getenv("IOQUAKE3_BIN") or shutil.which("ioquake3") or DEFAULT_BIN).resolve()
    data = Path(os.getenv("LOOPWORK_Q3_DATA") or ROOT / "build/q3ademo").resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Set IOQUAKE3_BIN to your ioquake3 executable, missing {binary}")
    if not (data / "demoq3/pak0.pk3").is_file():
        raise FileNotFoundError(f"Set LOOPWORK_Q3_DATA to the directory containing demoq3/pak0.pk3, missing {data}")
    return binary, data


def _engine(home: Path) -> subprocess.Popen[str]:
    binary, data = engine_paths()
    settings = {
        "com_standalone": 1,
        "com_basegame": "demoq3",
        "fs_basepath": str(data),
        "fs_homepath": str(home),
        "vm_ui": 0,
        "vm_cgame": 0,
        "vm_game": 0,
        "sv_pure": 0,
        "ttycon": 0,
        "net_enabled": 0,
        "r_fullscreen": 0,
        "r_mode": -1,
        "r_customwidth": 320,
        "r_customheight": 240,
        "r_picmip": 2,
        "com_maxfps": 100,
        "com_maxfpsUnfocused": 100,
        "com_maxfpsMinimized": 100,
        "sv_fps": 50,
        "s_initsound": 0,
        "in_mouse": 0,
        "com_introplayed": 1,
        "cl_renderer": "opengl1",
        "cl_run": 1,
        "cl_yawspeed": 110,
        "pmove_fixed": 1,
        "pmove_msec": 8,
        "bot_enable": 0,
    }
    args = [str(binary)]
    for key, value in settings.items():
        args.extend(["+set", key, str(value)])
    return subprocess.Popen(
        [*args, "+devmap", "q3dm1"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        env={
            **os.environ,
            "SDL_VIDEODRIVER": "offscreen",
            "SDL_AUDIODRIVER": "dummy",
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "LP_NUM_THREADS": "2",
        },
        cwd=home,
    )


class Quake:
    def __init__(self, target: int = 0, seconds: float = 8.0, realtime: bool = True, hz: float | None = None):
        if target not in range(len(TARGETS)):
            raise ValueError("Unknown Q3DM1 target")
        if not realtime:
            raise ValueError("Native ioquake3 runs continuously. Use realtime=True.")
        if not math.isfinite(seconds) or seconds < 0.02:
            raise ValueError("Allow at least one server tick")
        if hz is not None and not 0 < hz <= 50:
            raise ValueError("Use 0 < hz <= 50")
        self.target, self.goal, self.seconds = target, TARGETS[target], seconds
        self.period = 1 / hz if hz else 0.0
        self.lock = threading.Condition()
        self.ready = False
        self.closed = False
        self.failure = ""
        self.pose: tuple[int, int, int, int] | None = None
        self.started: float | None = None
        self.game_s = self.previous = 0.0
        self.done = self.success = False
        self.serial = self.accepted = self.samples = 0
        self.accepted_s = 0.0
        self.held: int | None = None
        self.initial = 0.0
        self.proc: subprocess.Popen[str] | None = None

    def _send(self, line: str) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("Open ioquake3 using a with block")
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read(self) -> None:
        """Keep sampling at engine cadence until a waypoint or deadline ends the trial."""
        assert self.proc and self.proc.stdout
        last = ""
        try:
            for line in self.proc.stdout:
                last = line.strip()[:200]
                with self.lock:
                    if self.closed:
                        return
                    if "entered the game" in line:
                        self.ready = True
                    elif (pose := POSE.match(line)) and not self.done:
                        now = time.monotonic()
                        if self.started is not None and now - self.started > self.seconds:
                            self.done = True
                        else:
                            self.pose = (int(pose[1]), int(pose[2]), int(pose[3]), int(pose[4]) % 360)
                            if self.started is not None:
                                self.game_s = now - self.started
                                self.samples += 1
                                self.success = math.dist(self.pose[:2], self.goal) <= RADIUS
                                self.done = self.success
                        if not self.done:
                            self._send("viewpos")
                    elif line.startswith("NAV_ACCEPT ") and self.started is not None and not self.done:
                        self.accepted_s = time.monotonic() - self.started
                        if self.accepted_s <= self.seconds:
                            self.accepted = int(line.split()[1])
                        else:
                            self.done = True
                    else:
                        continue
                    self.lock.notify_all()
        except (OSError, ValueError) as exc:
            last = str(exc)
        finally:
            with self.lock:
                if not self.closed:
                    self.failure = f"ioquake3 exited unexpectedly. Last message was {last}"
                self.lock.notify_all()

    def _wait(self, condition, timeout: float = 4) -> None:
        if not self.lock.wait_for(lambda: self.failure or condition(), timeout):
            raise TimeoutError("ioquake3 did not respond to the console")
        if self.failure:
            raise RuntimeError(self.failure)

    def __enter__(self) -> Quake:
        self.home = tempfile.TemporaryDirectory(prefix="loopwork-q3-")
        try:
            self.proc = _engine(Path(self.home.name))
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
            with self.lock:
                self._wait(lambda: self.ready, 15)
                self._send("setviewpos 656 1788 32 90")
            # The engine gives the player momentum on spawn. Let it settle first.
            time.sleep(0.85)
            with self.lock:
                self._send("viewpos")
                self._wait(lambda: self.pose is not None)
                assert self.pose is not None
                x, y, _, yaw = self.pose
                if x != 656 or abs(y - 1906) > 20 or yaw != 90:
                    raise RuntimeError(f"Unexpected Q3DM1 starting pose {self.pose}")
                self.initial = math.dist((x, y), self.goal)
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *args: object) -> None:
        with self.lock:
            self.closed = True
            if self.proc and self.proc.poll() is None:
                with contextlib.suppress(OSError):
                    self._send("quit")
        if self.proc:
            with self.proc:
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                self.reader.join(timeout=1)
            self.proc = None
        self.home.cleanup()

    def observe(self) -> dict:
        with self.lock:
            if self.proc is None:
                raise RuntimeError("Open ioquake3 using a with block")
            if self.started is None:
                self.started = time.monotonic()
            return self._state(None)

    def step(self, action: int) -> dict:
        if not isinstance(action, int) or action not in range(len(OPTIONS)):
            raise ValueError("Expected a zero-based index into options")
        with self.lock:
            if self.started is None or self.proc is None:
                raise RuntimeError("Observe the open game before issuing movement")
            if not self.done and time.monotonic() - self.started < self.seconds:
                self.serial += 1
                commands = []
                if action != self.held:
                    if self.held is not None:
                        commands.append("-" + KEYS[self.held])
                    commands.append("+" + KEYS[action])
                    self.held = action
                commands.append(f"echo NAV_ACCEPT {self.serial}")
                self._send("; ".join(commands))
                # Wait for a new camera sample after console acknowledgement, with an optional rate cap.
                self._wait(
                    lambda: (
                        self.done
                        or (
                            self.serial == self.accepted
                            and self.game_s > self.accepted_s
                            and self.game_s >= self.previous + self.period
                        )
                    ),
                    timeout=4 + min(self.seconds, self.period),
                )
                return self._state(action, expired=self.accepted != self.serial)
            self._wait(lambda: self.done)
            return self._state(action, expired=True)

    def _state(self, action: int | None, *, expired: bool = False) -> dict:
        assert self.pose and self.started is not None
        x, y, z, yaw = self.pose
        dx, dy = self.goal[0] - x, self.goal[1] - y
        distance = math.hypot(dx, dy)
        bearing = (math.degrees(math.atan2(dy, dx)) - yaw + 180) % 360 - 180
        angle = f"{abs(bearing):.0f} degrees to your {'left' if bearing > 0 else 'right'}"
        if abs(bearing) < 0.5:
            angle = "straight ahead"
        prompt = (
            f"Quake III Q3DM1 navigation. Reach a beacon within {RADIUS} map units. "
            f"It is {distance:.0f} units away, {angle}. "
            "Turning changes your heading. Walking carries momentum.\n\nQUESTION: Which movement do you choose?\n"
        )
        now = time.monotonic() - self.started
        dt = now - self.previous
        self.previous = now
        progress = self.initial - distance
        return dict(
            x=x,
            y=y,
            z=z,
            yaw=yaw,
            distance=distance,
            bearing=bearing,
            target=self.target,
            goal=self.goal,
            success=self.success,
            done=self.done,
            radius=RADIUS,
            frame=None,
            applied_frame=None,
            sample=self.samples,
            game_s=self.game_s,
            elapsed_s=now,
            dt_s=dt,
            action=None if expired else action,
            applied_s=self.accepted_s if action is not None and not expired else None,
            expired=expired,
            progress=progress,
            progress_fraction=progress / self.initial,
            prompt=prompt,
            options=list(OPTIONS),
        )


def steer(obs: dict) -> int:
    """Bearing-only feedback baseline using the same threshold as DOOM."""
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
    with Quake(target=args.target, seconds=args.seconds, hz=args.hz) as game:
        obs = game.observe()
        print(json.dumps(obs), flush=True)
        while not obs["done"]:
            obs = game.step(steer(obs) if args.policy == "steer" else 0)
            print(json.dumps(obs), flush=True)
