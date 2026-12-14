"""Re-render same-host E1M1 trials using their archived key acknowledgements.

Requires the existing space/vendor/doom.wasm, Node 18+ and FFmpeg with libx264.
Only recorded inputs drive the game. The engine generates every intermediate
frame and must match every archived position and heading exactly. The first
frame shows the starting pose, and the last shows the arrival or timeout.

    python scripts/replay_doom.py --seed 42 --passes 2
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import subprocess
import tempfile
from pathlib import Path

from live_doom import HERE, RADIUS, TARGETS, WASM

ROOT = HERE.parent
TRACES = ROOT / "paper/serving/colocated"
FPS = 35
WIDTH, HEIGHT = 640, 400


def trial(arm: str, target: int, seed: int, passes: int) -> dict:
    with gzip.open(TRACES / f"doom-{arm}.json.gz", "rt") as file:
        data = json.load(file)
    if data["meta"]["transport"] != "colocated" or data["meta"]["arm"] != arm:
        raise ValueError("Unexpected archive")
    (row,) = [r for r in data["rows"] if (r["target"], r["seed"], r["policy"]) == (target, seed, passes)]
    if row["task"] != "doom" or tuple(row["goal"]) != TARGETS[target] or row["radius"] != RADIUS:
        raise ValueError("Unexpected E1M1 route")
    row["initial"] = dict(zip(data["initial_columns"], row["initial"], strict=True))
    row["steps"] = [dict(zip(data["step_columns"], s, strict=True)) for s in row["steps"]]
    return row


def commands(row: dict) -> dict[int, int]:
    """Map applied inputs to their first tick, omitting requests that expired in flight."""
    actions = {}
    last = 0
    for i, s in enumerate(row["steps"]):
        action, frame = s["request"], s["applied_at"]
        if action not in range(4) or int(s["order"][s["choice"]]) != action:
            raise ValueError("Recorded key differs from model choice")
        if frame is None:
            if i != len(row["steps"]) - 1:
                raise ValueError("Unexpected expired key")
        elif last < frame <= s["clock"]:
            actions[frame] = action
        else:
            raise ValueError("Invalid input timestamp")
        last = s["clock"]
    return actions


def render(row: dict, actions: dict[int, int], output: Path, ffmpeg: str) -> list[dict]:
    end = row["steps"][-1]["clock"]
    payload = "".join(json.dumps({"frame": i, "action": actions.get(i)}) + "\n" for i in range(end + 1))
    config = dict(
        wasm=str(WASM), goal=row["goal"], radius=row["radius"], seconds=row["seconds"], realtime=False, capture=True
    )
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgba",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "10",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(FPS),
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        result = subprocess.run(
            ["node", HERE / "live_doom.cjs", json.dumps(config)],
            input=payload,
            stdout=encoder.stdin,
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
            check=False,
        )
        encoder.stdin.close()
        if result.returncode:
            raise RuntimeError(result.stderr[-1500:])
        if encoder.wait(timeout=30):
            raise RuntimeError("Video encoding failed")
    return [json.loads(line) for line in result.stderr.splitlines()]


def verify(row: dict, actions: dict[int, int], states: list[dict]) -> list[dict]:
    samples = [row["initial"], *row["steps"]]
    if len(states) != samples[-1]["clock"] + 1 or states[-1]["success"] != row["success"] or not states[-1]["done"]:
        raise ValueError("Replay ended at the wrong time or with the wrong result")
    for sample in samples:
        index = sample["clock"]
        if any(states[index][k] != sample[k] for k in ("x", "y", "yaw")):
            raise ValueError(f"Engine pose differs from the recorded trial at tick {index}")
    frames = []
    held = None
    for i, state in enumerate(states):
        if state["frame"] != i or state["action"] != actions.get(i) or state["expired"]:
            raise ValueError(f"Input or tick mismatch at {i}")
        held = actions.get(i, held)
        x, y, yaw = (state[k] for k in ("x", "y", "yaw"))
        dx, dy = row["goal"][0] - x, row["goal"][1] - y
        bearing = (math.degrees(math.atan2(dy, dx)) - yaw + 180) % 360 - 180
        frames.append(
            dict(frame=i, t=i / FPS, x=x, y=y, yaw=yaw, bearing=bearing, distance=math.hypot(dx, dy), action=held)
        )
    return frames


def replay(arm: str, target: int, seed: int, passes: int, *, out: Path, ffmpeg: str) -> None:
    row = trial(arm, target, seed, passes)
    actions = commands(row)
    stem = f"doom-{arm}-{target}"
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        clip = Path(temp) / f"{stem}.mp4"
        states = render(row, actions, clip, ffmpeg)
        frames = verify(row, actions, states)
        meta = dict(
            arm=arm,
            target=target,
            seed=seed,
            policy=passes,
            fps=FPS,
            width=WIDTH,
            height=HEIGHT,
            goal=row["goal"],
            radius=row["radius"],
            success=row["success"],
            end_frame=len(frames) - 1,
            verified_samples=len(row["steps"]) + 1,
            frames=frames,
        )
        sidecar = clip.with_suffix(".json")
        sidecar.write_text(json.dumps(meta, allow_nan=False, separators=(",", ":")) + "\n")
        clip.replace(out / clip.name)
        sidecar.replace(out / sidecar.name)
    print(
        stem, "frames", len(frames), "verified poses", meta["verified_samples"], "reached", row["success"], flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    parser.add_argument("--passes", type=int, default=2, choices=range(1, 5))
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["base", "elastic", "decision"],
        choices=("base", "elastic", "decision", "fixed", "sampled"),
    )
    parser.add_argument("--targets", type=int, nargs="+", default=[0, 1, 2], choices=range(len(TARGETS)))
    parser.add_argument("--out", type=Path, default=ROOT / "build/controls/footage")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    for target in args.targets:
        for arm in args.arms:
            replay(arm, target, args.seed, args.passes, out=args.out, ffmpeg=args.ffmpeg)
