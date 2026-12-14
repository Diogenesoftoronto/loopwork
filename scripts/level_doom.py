"""Deterministic, movement-only playthrough of the supplied E1M1 engine.

Written routes and door interactions, optional imitation steering for all travel.
Nothing in engine memory is modified. No image, map or network inference.
Call with python scripts/level_doom.py elastic-2 --no-render
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parent / "build" / "level" / "doom"
FPS = 35
KEYS = ("forward", "left", "right", "back")
POINTS = [
    ("Lobby", 1056, -3050, 62, None),
    ("East bend", 1264, -2928, 52, None),
    ("Corridor", 1308, -2558, 40, None),
    ("First door", 1536, -2496, 45, "door"),
    ("Entry", 1720, -2496, 50, None),
    ("North hall", 1920, -2416, 50, None),
    ("Side passage", 2064, -2632, 45, None),
    ("East passage", 2500, -2630, 58, None),
    ("Steps", 2740, -2635, 45, None),
    ("South bend", 2920, -2770, 60, None),
    ("Gallery", 2940, -3010, 50, None),
    ("Walkway", 2990, -3280, 90, None),
    ("South hall", 3008, -3680, 52, None),
    ("Second door", 3008, -4016, 45, "door"),
    ("Antechamber", 3008, -4256, 50, None),
    ("Third door", 3008, -4632, 42, "door"),
    ("Exit room", 3008, -4770, 35, None),
    ("Exit switch", 2912, -4768, 48, "exit"),
]
ARM_NAMES = ("elastic-3", "elastic-2", "decision-2", "base-3", "scripted")


def position(o, idx):
    title, tx, ty, radius, interaction = POINTS[idx]
    dx, dy = tx - o["x"], ty - o["y"]
    return dict(
        waypoint=idx + 1,
        label=title,
        goal=[tx, ty],
        radius=radius,
        interaction=interaction,
        bearing=(math.degrees(math.atan2(dy, dx)) - o["yaw"] + 180) % 360 - 180,
        distance=math.hypot(dx, dy),
    )


def steer(obs):
    a = obs["bearing"]
    return 0 if abs(a) < 15 else 1 if a > 0 else 2


def render_command(ffmpeg, path):
    return [
        str(ffmpeg),
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgba",
        "-video_size",
        "640x400",
        "-framerate",
        "35",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "12",
        "-threads",
        "4",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "35",
        "-movflags",
        "+faststart",
        str(path),
    ]


def run(
    policy=None,
    *,
    out=DEFAULT,
    name="scripted",
    repeats=None,
    max_ticks=200,
    render=True,
    ffmpeg=None,
    model=None,
    choose=None,
):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    path = out / name
    if repeats is None:
        repeats = 3
    if ffmpeg is None:
        ffmpeg = os.getenv("FFMPEG", "ffmpeg")
    frames: list[dict] = []
    events = []
    decisions = []

    def event(kind, **kwargs):
        events.append(
            dict(
                kind=kind,
                frame=o["frame"],
                t=o["frame"] / FPS,
                waypoint=idx + 1,
                label=POINTS[idx][0],
                x=o["x"],
                y=o["y"],
                yaw=o["yaw"],
                **kwargs,
            )
        )

    with contextlib.ExitStack() as ctx:
        command = ["node", str(HERE / "level_doom.cjs")]
        fds = []
        if render:
            encoder = ctx.enter_context(
                subprocess.Popen(render_command(ffmpeg, path.with_suffix(".mp4")), stdin=subprocess.PIPE)
            )
            assert encoder.stdin is not None
            sink = encoder.stdin
            fds = [sink.fileno()]
            command.append(str(fds[0]))
        p = ctx.enter_context(
            subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, pass_fds=fds)
        )

        assert p.stdin is not None and p.stdout is not None
        incoming, outgoing = p.stdout, p.stdin

        def request(**inputs):
            outgoing.write(json.dumps(inputs) + "\n")
            outgoing.flush()
            return json.loads(incoming.readline())

        o = json.loads(incoming.readline())
        sha = o.pop("sha")
        idx = 0
        frames.append(dict(**o, **position(o, idx), buttons=[], source="start", t=0))

        def step(buttons, source):
            nonlocal o
            before = o
            o = request(buttons=buttons)
            if o["tic"] != o["frame"]:
                raise RuntimeError("Inconsistent engine clock")
            if o["frame"] != before["frame"] + 1 and not o["transition"]:
                raise RuntimeError("Unexpected frame skip")
            for k in range(before["frame"] + 1, o["frame"] + 1):
                # During the built-in screen wipe no controllable world pose is available.
                pose: dict = dict(o, frame=k, tic=k, t=k / FPS)
                if o["transition"]:
                    pose.update(
                        x=None,
                        y=None,
                        z=None,
                        yaw=None,
                        bearing=None,
                        distance=None,
                        goal=None,
                        waypoint=idx + 1,
                        label="Intermission",
                    )
                else:
                    pose.update(position(o, idx))
                frames.append(dict(**pose, buttons=buttons, source=source))

        status = "running"
        for idx, pt in enumerate(POINTS):
            label, _, _, radius, interaction = pt
            event("waypoint-start")
            begin = o["frame"]
            while position(o, idx)["distance"] > radius and o["frame"] - begin < max_ticks:
                obs = dict(**o, **position(o, idx))
                move = int((policy or steer)(obs))
                if move not in range(4):
                    raise ValueError(move)
                source = "student" if policy else "scripted-steering"
                decisions.append(
                    dict(
                        frame=o["frame"],
                        waypoint=idx + 1,
                        bearing=obs["bearing"],
                        distance=obs["distance"],
                        move=move,
                        key=KEYS[move],
                        source=source,
                    )
                )
                for _ in range(repeats):
                    step([KEYS[move]], source)
                    if position(o, idx)["distance"] <= radius or o["frame"] - begin >= max_ticks:
                        break
            if position(o, idx)["distance"] > radius:
                status = "waypoint-timeout"
                event(status)
                break
            event("waypoint-reached")
            use = interaction is not None
            if choose is not None:
                result = choose(label, idx + 1)
                event("landmark-choice", **result)
                if result["picked"] == "stop":
                    status = "stopped"
                    break
                use = result["picked"] == "use"
                if not use and interaction == "exit":
                    status = "passed-exit"
                    break
            if use:
                interaction = interaction or "extra"
                # On entering a marked interaction zone, let momentum settle and face the marked switch.
                for _ in range(20):
                    a = position(o, idx)["bearing"]
                    step([] if abs(a) < 3 else ["left"] if a > 0 else ["right"], interaction + "-alignment")
                step(["use"], interaction + "-use")
                event(interaction + "-use")
                for _ in range(22):
                    step([], interaction + "-wait")
                    if o["transition"]:
                        break
                if interaction == "exit":
                    status = "finished" if o["transition"] else "exit-not-activated"
                    if o["transition"]:
                        event("intermission")
                        # Leave the game's own result on screen for three seconds.
                        for _ in range(3 * FPS):
                            step([], "intermission")
                    break
                if o["transition"]:
                    raise RuntimeError("Unexpected level change at door")
        outgoing.close()
        if p.wait(timeout=5):
            raise RuntimeError("Engine bridge failed")
        if render:
            sink.close()
            if encoder.wait(timeout=90):
                raise RuntimeError("FFmpeg failed")
    use = [e for e in events if e["kind"] == "door-use"]
    crossings = []
    for gate, index, sign, axis, line in (
        ("east", 4, 1, "x", 1552),
        ("south", 14, -1, "y", -4032),
        ("exit-room", 16, -1, "y", -4648),
    ):
        activated = next((e for e in use if e["waypoint"] == index), None)
        if activated:
            crossing = next(
                (
                    f
                    for f in frames
                    if f["frame"] > activated["frame"] and f[axis] is not None and sign * (f[axis] - line) > 16
                ),
                None,
            )
            if crossing:
                crossings.append(
                    dict(gate=gate, frame=crossing["frame"], t=crossing["t"], x=crossing["x"], y=crossing["y"])
                )
    if status == "finished" and (
        len(crossings) != 3 or len([e for e in events if e["kind"] == "waypoint-reached"]) != len(POINTS)
    ):
        raise RuntimeError("A door or waypoint was missed")
    exit_event = next((e for e in events if e["kind"] == "exit-use"), None)
    result = dict(
        name=name,
        engine_sha256=sha,
        level="E1M1",
        fps=FPS,
        width=640,
        height=400,
        frame_count=len(frames),
        status=status,
        success=status == "finished",
        end_frame=frames[-1]["frame"],
        last_waypoint=idx + 1,
        exit_t=exit_event["t"] if exit_event else None,
        exit_frame=exit_event["frame"] if exit_event else None,
        model=model,
        steering="imitation policy" if policy else "scripted 15 degrees",
        repeat_tics=repeats,
        waypoint_timeout_ticks=max_ticks,
        route="scripted waypoints",
        interaction="scripted alignment, use, wait"
        if choose is None
        else "model decides whether to interact; scripted alignment and wait",
        events=events,
        door_crossings=crossings,
        decisions=decisions,
        frames=frames,
    )
    path.with_suffix(".json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print(
        name,
        {k: result[k] for k in ("success", "status", "last_waypoint", "exit_t", "frame_count")},
        "moves",
        len(decisions),
        "door crossings",
        len(crossings),
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--repeat", type=int)
    args = parser.parse_args()
    for arm in args.arms or ARM_NAMES:
        f = model = None
        if arm != "scripted":
            from steering_student import fit, policy

            name, k = arm.split("-")
            f = policy(name, int(k))
            model = fit(name, int(k))
        run(f, name=arm, out=args.out, model=model, repeats=args.repeat, render=not args.no_render, ffmpeg=args.ffmpeg)
