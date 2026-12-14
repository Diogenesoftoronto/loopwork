"""Synchronize three real trials per goal and show the text decision behind each input.

The companion clips are engine replays. The overlay, finishing times, option
orders and scores are computed from the public traces, never from the pixels.
Requires Pillow, NumPy and an FFmpeg executable with libx264.
"""

# Drawing helpers take coordinates, paint and type settings together.
# ruff: noqa: PLR0917
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import os
import subprocess
import tempfile
import wave
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "paper/fonts"
ARMS = ("base", "elastic", "decision")
LABELS = ("Base Inkling", "Halo dialogue", "Decision adapter")
COLORS = ("#ffb575", "#74e9bc", "#aabeea")
DIRECTIONS = ("Straight ahead", "To the left", "To the right")
KEYS = ("Forward", "Turn left", "Turn right", "Backward")
BG = "#0b1c1a"
PANEL = "#142d29"
BORDER = "#32504a"
INK = "#f4f7f3"
MUTED = "#abc2bc"
MINT = "#80efbc"
W, H = 1920, 1080
PAUSE = 2
RUN = 8
HOLD = 1
ROUND = PAUSE + RUN + HOLD
FINAL = 4
CAPTION = {
    "doom": "DOOM    /    E1M1",
    "quake": "Quake III    /    Q3DM1",
}
SOURCE = {
    "doom": "Engine replay from recorded inputs     ·     35 Hz     ·     Same H200 host",
    "quake": "Camera reconstructed from logged positions and headings     ·     Remote H200",
}


@lru_cache(maxsize=64)
def font(size, bold=False):
    weight = "Bold" if bold else "Semibold"
    return ImageFont.truetype(str(FONTS / f"SourceSans3-{weight}.ttf"), size)


def text(d, x, y, value, size=28, c=INK, bold=False, anchor="lm"):
    d.text((x, y), str(value), fill=c, font=font(size, bold), anchor=anchor)


def rect(d, box, c, r=10, stroke=None):
    d.rounded_rectangle(box, r, fill=c, outline=stroke, width=2)


def dot(d, x, y, r, c):
    d.ellipse((x - r, y - r, x + r, y + r), fill=c)


def arrow(d, x, y, angle, c, scale=1):
    a = math.radians(angle)
    pts = [
        (x + (u * math.cos(a) - v * math.sin(a)) * scale, y + (u * math.sin(a) + v * math.cos(a)) * scale)
        for u, v in [(0, -29), (20, 22), (0, 12), (-20, 22)]
    ]
    d.polygon(pts, fill=c)


def load(game, arm, target):
    folder = "colocated/" if game == "doom" else ""
    with gzip.open(ROOT / f"paper/serving/{folder}{game}-{arm}.json.gz", "rt") as f:
        data = json.load(f)
    (trial,) = [r for r in data["rows"] if (r["target"], r["seed"], r["policy"]) == (target, 42, 2)]
    steps = [dict(zip(data["step_columns"], s, strict=True)) for s in trial["steps"]]
    pose = dict(zip(data["initial_columns"], trial["initial"], strict=True))
    # Each response describes the PREVIOUS observation, never the post-action state.
    events = []
    scale = 35 if game == "doom" else 1e6
    for step in steps:
        dx, dy = trial["goal"][0] - pose["x"], trial["goal"][1] - pose["y"]
        angle = (math.degrees(math.atan2(dy, dx)) - pose["yaw"] + 180) % 360 - 180
        if int(step["order"][step["choice"]]) != step["request"]:
            raise ValueError("Input differs from the recorded shuffle")
        if step["applied_at"] is not None:
            events.append(
                dict(
                    t=step["applied_at"] / scale,
                    x=pose["x"],
                    y=pose["y"],
                    yaw=pose["yaw"],
                    order=step["order"],
                    choice=step["choice"],
                    conf=step["confidence_ppm"] / 1e6,
                    delay=step["ready_ns"] / 1e6,
                    angle=angle,
                    distance=math.hypot(dx, dy),
                )
            )
        pose = step
    return dict(
        events=events,
        times=[e["t"] for e in events],
        goal=trial["goal"],
        success=trial["success"],
        end=pose["clock"] / scale if trial["success"] else RUN,
        final=(pose["x"], pose["y"], pose["yaw"]),
    )


def map_bounds(rows):
    xy = (
        [r["goal"] for r in rows]
        + [r["final"][:2] for r in rows]
        + [(e["x"], e["y"]) for r in rows for e in r["events"]]
    )
    xs, ys = zip(*xy, strict=True)
    return (
        (min(xs) + max(xs)) / 2,
        (min(ys) + max(ys)) / 2,
        min(188 / (max(xs) - min(xs) + 155), 163 / (max(ys) - min(ys) + 155)),
    )


def trace(d, cx, cy, row, bounds, idx, done, color):
    ox, oy, scale = bounds

    def project(x, y):
        return round(cx + (x - ox) * scale), round(cy - (y - oy) * scale)

    rect(d, (cx - 107, cy - 94, cx + 107, cy + 94), BG, 12)
    for i in range(-2, 3):
        for j in range(-2, 3):
            dot(d, cx + i * 39, cy + j * 34, 1, BORDER)
    gx, gy = project(*row["goal"])
    r = max(6, round(56 * scale))
    d.ellipse((gx - r, gy - r, gx + r, gy + r), fill="#22493b", outline=MINT, width=2)
    dot(d, gx, gy, 3, MINT)
    points = [project(e["x"], e["y"]) for e in row["events"][: idx + 1]]
    yaw = row["events"][idx]["yaw"]
    if done:
        x, y, yaw = row["final"]
        points.append(project(x, y))
    d.line(points, fill=color, width=4, joint="curve")
    dot(d, *points[0], 4, INK)
    arrow(d, *points[-1], 90 - yaw, INK, 0.43)


def model_view(d, x, row, idx, color, done, bounds):
    e = row["events"][idx]
    angle = e["angle"]
    facing = "Straight ahead" if abs(angle) < 0.5 else f"{abs(angle):.0f}° " + ("left" if angle > 0 else "right")
    text(d, x + 20, 588, "MODEL VIEW", 23, MUTED, True)
    text(d, x + 580, 588, f"Last choice {idx + 1:02d}    /    {e['delay']:.1f} ms", 24, INK, True, "rm")
    trace(d, x + 472, 703, row, bounds, idx, done, color)
    # Relative bearing. The model was given the rounded numbers in text.
    d.ellipse((x + 24, 629, x + 148, 753), fill=BG, outline=BORDER, width=3)
    dot(d, x + 86, 636, 4, MUTED)
    arrow(d, x + 86, 691, -angle, color, 1.55)
    text(d, x + 168, 663, f"{e['distance']:.0f} units", 38, INK, True)
    text(d, x + 168, 711, facing, 27, color, True)
    text(d, x + 20, 821, "Shuffled moves", 24, MUTED)
    text(d, x + 580, 821, f"Choice probability   {e['conf']:.0%}", 23, color, True, "rm")
    for i, n in enumerate(e["order"]):
        px = x + 20 + (i % 2) * 286
        py = 849 + 64 * (i // 2)
        hit = i == e["choice"]
        rect(d, (px, py, px + 274, py + 54), "#203c36" if hit else "#192f2c", 9, color if hit else BORDER)
        if hit:
            rect(d, (px + 1, py + 2, px + 7, py + 52), color, 3)
        text(d, px + 17, py + 26, "ABCD"[i], 26, color if hit else MUTED, True)
        text(d, px + 53, py + 26, KEYS[int(n)], 30, color if hit else MUTED, True)


@lru_cache(maxsize=1)
def logo():
    im = (
        Image.open(ROOT / "space/assets/brand/notorganic-knot.png")
        .convert("RGBA")
        .resize((61, 61), Image.Resampling.LANCZOS)
    )
    out = Image.new("RGBA", im.size, MINT)
    out.putalpha(im.getchannel("A"))
    return out


def header(im, d, game):
    im.paste(logo(), (40, 23), logo())
    text(d, 116, 51, "Not Organic", 34, INK, True)
    text(d, 344, 51, "/", 31, BORDER, True)
    text(d, 386, 51, CAPTION[game], 33, INK, True)
    text(d, 1880, 51, "INKLING-2-MINI      /      TWO PASSES      /      SEED 42", 25, MUTED, True, "rm")
    d.line((40, 97, 1880, 97), fill=BORDER, width=2)
    text(d, 40, 1034, SOURCE[game], 24, MUTED)
    text(d, 1880, 1034, "Input in words     ·     Route map for viewers only", 24, MUTED, False, "rm")


def paint(game, target, rows, t, frames, bounds):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    header(im, d, game)
    text(d, 40, 146, f"0{target + 1}  /  03", 31, MINT, True)
    text(d, 207, 144, DIRECTIONS[target], 48, INK, True)
    text(d, 705, 144, "Reach the green circle in 8 seconds", 32, MUTED)
    clock = "FIRST CHOICE  ·  PAUSED" if t < 0 else ("ROUND COMPLETE" if t >= RUN else f"{t:05.2f} s    /    8.00 s")
    text(d, 1880, 144, clock, 32, MINT, True, "rm")
    d.line((40, 191, 1880, 191), fill=BORDER, width=5)
    if t > 0:
        d.line((40, 191, 40 + 1840 * min(t / 8, 1), 191), fill=MINT, width=5)
    for i, (r, pov, color) in enumerate(zip(rows, frames, COLORS, strict=True)):
        x = 40 + 620 * i
        rect(d, (x, 216, x + 600, 992), PANEL, 16)
        text(d, x + 20, 255, LABELS[i], 35, color, True)
        done = t >= r["end"]
        if done:
            status = f"Goal  {r['end']:.2f} s" if r["success"] else "Time up"
        else:
            status = "First move" if t < 0 else "Moving"
        text(d, x + 580, 255, status, 27, MINT if done and r["success"] else MUTED, True, "rm")
        im.paste(pov, (x, 294))
        idx = max(0, bisect.bisect_right(r["times"], t) - 1)
        model_view(d, x, r, idx, color, done, bounds)
        if done:
            rect(d, (x + 15, 491, x + 251, 536), MINT if r["success"] else BG, 8)
            text(
                d,
                x + 133,
                513,
                "TARGET REACHED" if r["success"] else "TIMED OUT",
                25,
                BG if r["success"] else INK,
                True,
                "mm",
            )
    return im


def scorecard(game, rounds):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    header(im, d, game)
    text(d, 66, 207, "Three routes. Which model got there?", 65, INK, True)
    text(d, 66, 287, "Time to enter the target circle   /   One recorded trial per direction", 34, MUTED)
    cols = [770, 1075, 1380, 1700]
    for x, name in zip(cols, [*DIRECTIONS, "Completed"], strict=True):
        text(d, x, 388, name, 31, MUTED, True, "mm")
    for i, (name, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        y = 493 + i * 142
        rect(d, (52, y - 61, 1868, y + 61), PANEL, 16)
        text(d, 89, y, name, 48, color, True)
        for x, rows in zip(cols[:3], rounds, strict=True):
            r = rows[i]
            val = f"{r['end']:.2f} s" if r["success"] else "Time up"
            text(d, x, y, val, 43, INK if r["success"] else MUTED, True, "mm")
        text(d, cols[-1], y, f"{sum(r[i]['success'] for r in rounds)} / 3", 52, color, True, "mm")
    text(
        d,
        66,
        930,
        "These are three runs at one depth. The paper covers three menu seeds and up to four passes.",
        32,
        MUTED,
    )
    return im


class Movie:
    def __init__(self, game, arm, target, folder, ffmpeg, fps):
        base = folder / f"{game}-{arm}-{target}"
        source = base.with_suffix(".mp4")
        if not source.is_file():
            raise FileNotFoundError(source)
        # Tight spectator crop keeps the original menu and status panel out of the overlay.
        crop = (
            "crop=470:204:84:26,scale=600:260:flags=lanczos,eq=gamma=1.30"
            if game == "doom"
            else "scale=600:260:force_original_aspect_ratio=increase,crop=600:260,eq=gamma=1.1"
        )
        self.proc = subprocess.Popen(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-i",
                str(source),
                "-an",
                "-vf",
                f"fps={fps},{crop}",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
        )
        self.idx = -1
        self.ended = False
        self.frame = None

    def get(self, n):
        assert self.proc.stdout
        while n > self.idx and not self.ended:
            buf = self.proc.stdout.read(600 * 260 * 3)
            if not buf:
                self.ended = True
                if self.proc.wait() != 0 or self.idx < 0:
                    raise RuntimeError("Video decoder failed")
                break
            self.idx += 1
            self.frame = Image.frombytes("RGB", (600, 260), buf)
        return self.frame

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        if self.proc.stdout:
            self.proc.stdout.close()
        self.proc.wait()


def audio(path, rounds):
    # Quiet, original synthesized cues. No game audio.
    rate = 48000
    out = np.zeros(rate * (3 * ROUND + FINAL))

    def sound(t, hz, duration=0.32, vol=0.10):
        s = np.arange(round(duration * rate)) / rate
        env = np.minimum(1, s / 0.008) * np.exp(-6 * s / duration)
        i = round(t * rate)
        out[i : i + len(s)] += vol * env * (np.sin(2 * math.pi * s * hz) + 0.15 * np.sin(4 * math.pi * s * hz))

    for i, rows in enumerate(rounds):
        t = i * ROUND
        sound(t + 0.04, 392)
        sound(t + 1, 392)
        sound(t + PAUSE, 784)
        for j, r in enumerate(rows):
            if r["success"]:
                u = t + PAUSE + r["end"]
                sound(u, [440, 554, 659][j])
                sound(u + 0.12, [659, 830, 988][j], 0.6)
    for i, f in enumerate([392, 494, 587, 784]):
        sound(3 * ROUND + 0.13 * i, f, 0.84)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, rate, 0, "NONE", ""))
        handle.writeframes((out * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("game", choices=["doom", "quake"])
    ap.add_argument("--folder", type=Path, default=ROOT / "build/controls/footage")
    ap.add_argument("--out", type=Path, default=ROOT / "build/controls")
    ap.add_argument("--ffmpeg", default=os.getenv("IMAGEIO_FFMPEG_EXE", "ffmpeg"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    game = args.game
    fps = 35 if game == "doom" else 30
    args.out.mkdir(exist_ok=True, parents=True)
    rounds = [[load(game, a, j) for a in ARMS] for j in range(3)]
    path = args.out / f"{game}-race.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        music = Path(tmp) / "cue.wav"
        audio(music, rounds)
        if not args.check:
            proc = subprocess.Popen(
                [
                    args.ffmpeg,
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-video_size",
                    f"{W}x{H}",
                    "-framerate",
                    str(fps),
                    "-i",
                    "pipe:0",
                    "-i",
                    str(music),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-threads",
                    "7",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-movflags",
                    "+faststart",
                    str(path),
                ],
                stdin=subprocess.PIPE,
            )
            sink = proc.stdin
            assert sink is not None
        for target, rs in enumerate(rounds):
            bounds = map_bounds(rs)
            with ExitStack() as stack:
                videos = [Movie(game, a, target, args.folder, args.ffmpeg, fps) for a in ARMS]
                for video in videos:
                    stack.callback(video.close)

                def frame(tick, videos=videos, rs=rs, target=target, bounds=bounds):
                    t = tick / fps
                    pov = [v.get(max(0, min(tick, math.ceil(r["end"] * fps)))) for v, r in zip(videos, rs, strict=True)]
                    return paint(game, target, rs, t, pov, bounds)

                if args.check:
                    frame(-1).save(args.out / f"{game}-first-{target}.png")
                    frame(fps * 3).save(args.out / f"{game}-three-{target}.png")
                    continue
                pre = frame(-1).tobytes()
                for _ in range(PAUSE * fps):
                    sink.write(pre)
                for tick in range(RUN * fps):
                    sink.write(frame(tick).tobytes())
                post = frame(RUN * fps).tobytes()
                for _ in range(HOLD * fps):
                    sink.write(post)
                print("round", target + 1, "decoded through", [v.idx for v in videos], flush=True)
        summary = scorecard(game, rounds)
        if args.check:
            summary.save(args.out / f"{game}-finish.png")
            return
        post = summary.tobytes()
        for _ in range(FINAL * fps):
            sink.write(post)
        sink.close()
        if proc.wait() != 0:
            raise RuntimeError("Movie encoder failed")
        print(path)


if __name__ == "__main__":
    main()
