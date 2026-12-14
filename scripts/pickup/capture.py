"""Capture the two real-time offscreen OpenGL framebuffers using a temporary Linux x86-64 renderer.

The local renderer requires a C compiler. Set CC to override the compiler, and
IMAGEIO_FFMPEG_EXE to select an ffmpeg executable with libx264.
"""

from __future__ import annotations

import bisect
import math
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path

WIDTH, HEIGHT = 800, 600


@cache
def get_ffmpeg() -> str:
    exe = os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("Set IMAGEIO_FFMPEG_EXE or add ffmpeg to PATH")
    encoders = subprocess.check_output([exe, "-hide_banner", "-encoders"], text=True)
    if " libx264 " not in encoders:
        raise RuntimeError("Set IMAGEIO_FFMPEG_EXE to a local ffmpeg build with libx264")
    return exe


def build(directory: Path) -> Path:
    """Build only the local capture adapter. The original game installation is left intact."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise FileNotFoundError("Set CC or install a C compiler to capture video")
    output = directory / "renderer_record_x86_64.so"
    subprocess.run(
        [
            cc,
            "-std=c11",
            "-O2",
            "-fPIC",
            "-shared",
            f"-DWIDTH={WIDTH}",
            f"-DHEIGHT={HEIGHT}",
            Path(__file__).with_suffix(".c"),
            "-o",
            output,
            "-ldl",
        ],
        check=True,
    )
    return output


def encode(directory, out, t0, duration, fps=30):
    stamps = [int(x) / 1e9 - t0 for x in (directory / "stamps").read_text().splitlines()]
    if not stamps or stamps[0] > 0 or stamps[-1] < duration or stamps != sorted(stamps):
        raise ValueError("Framebuffer timestamps do not cover the full trial")
    framebytes = WIDTH * HEIGHT * 3
    if (directory / "frames.rgb").stat().st_size != framebytes * len(stamps):
        raise ValueError("Incomplete framebuffer recording")
    count = math.ceil(duration * fps) + 1
    indices = [bisect.bisect_right(stamps, min(duration, t / fps)) - 1 for t in range(count)]
    # Use the most recent native frame at each sample time, including the terminal endpoint.
    with subprocess.Popen(
        [
            get_ffmpeg(),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-vf",
            "vflip",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out,
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        assert encoder.stdin is not None
        with (directory / "frames.rgb").open("rb") as f:
            for i in indices:
                f.seek(i * framebytes)
                encoder.stdin.write(f.read(framebytes))
        encoder.stdin.close()
        if encoder.wait(timeout=30):
            raise RuntimeError("Encoding failed")
    return dict(
        path=out.name,
        width=WIDTH,
        height=HEIGHT,
        fps=fps,
        frames=count,
        source_times_s=[stamps[i] for i in indices],
        method="Live native ioquake3 OpenGL framebuffer at monotonic timestamps, resampled to the last completed image.",
    )
