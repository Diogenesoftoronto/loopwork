"""Replay archived input events in the original game engines. No model or network required."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(obj):
    body = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


def request(proc, obj):
    if obj is not None:
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()
    data = proc.stdout.readline()
    if not data:
        raise RuntimeError("No reply from game")
    return json.loads(data)


def underrun(run):
    with Image.open(ROOT / "space/vendor/underrun/m/l1.png") as im:
        pixels = base64.b64encode(im.convert("RGBA").tobytes()).decode()
    with subprocess.Popen(
        ["node", HERE / "underrun.cjs"], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as game:
        state = request(game, dict(op="init", seed=42, rgba=pixels))
        if digest(state["manifest"]) != run["manifest_sha256"] or state["online"] != 0:
            raise ValueError("New revision or start state")
        track = []
        for direction, n in run["inputs"]:
            state = request(game, dict(op="move", dir=direction, frames=n))
            track.extend(state["paths"])
        if state["online"] != run["online"] or state["tick"] != run["tick"] or digest(track) != run["track_sha256"]:
            raise ValueError("Replayed timeline differs")
    return len(track)


def magnet(run, source):
    with subprocess.Popen(
        ["node", HERE / "magnet.cjs", "42", source], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as game:
        hashes = []
        solved = 0
        for event in [None, *run["inputs"]]:
            state = request(game, event)
            hashes.append(hashlib.sha256(base64.b64decode(state["png"])).hexdigest())
            solved = max(solved, state.get("solvedTicks", 0))
        if (
            digest(hashes) != run["frame_sha256"]
            or solved != run["solved_ticks"]
            or state["stageCount"] != run["stage"]
        ):
            raise ValueError("Replayed board or frames differ")
    return len(hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--magnet", type=Path, help="Directory containing verified bundle.js and magnetblocks.txt")
    args = parser.parse_args()
    archive = json.loads(gzip.decompress((ROOT / "paper/episodes.json.gz").read_bytes()))
    for seed, trial in archive["underrun"]["inkling"].items():
        print(f"UNDERRUN, seed {seed}, {underrun(trial)} ticks matched")
    if args.magnet:
        for policy, trials in archive["magnet_blocks"].items():
            for seed, trial in trials.items():
                print(f"Magnet Blocks, {policy}, seed {seed}, {magnet(trial, args.magnet.resolve())} frames matched")
