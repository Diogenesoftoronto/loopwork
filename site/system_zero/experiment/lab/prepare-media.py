"""Compress the film and its two separated stems for the offline player."""

import subprocess as sp

from common import FF, OUT, SRC


def ff(*args):
    sp.run([FF, "-loglevel", "error", "-y", *args], check=True)


ff(
    "-i",
    SRC,
    "-map",
    "0:v",
    "-map",
    "0:a",
    "-vf",
    "fps=8,scale=768:432",
    "-c:v",
    "libvpx-vp9",
    "-threads",
    "6",
    "-row-mt",
    "1",
    "-g",
    "24",
    "-b:v",
    "0",
    "-crf",
    "32",
    "-cpu-used",
    "4",
    "-c:a",
    "libvorbis",
    "-q:a",
    "3",
    OUT / "demo.webm",
)
ff("-ss", "22.46", "-i", SRC, "-frames:v", "1", "-vf", "scale=768:432", "-q:v", "2", OUT / "poster.jpg")
for name in ("voice", "background"):
    ff("-i", OUT / (name + ".mp3"), "-ac", "1", "-b:a", "56k", OUT / (name + "-small.mp3"))
