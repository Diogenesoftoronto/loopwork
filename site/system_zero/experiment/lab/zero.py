"""Run the two local paths on new input. Example calls are in README.md."""

import argparse
import json
import os
import subprocess as sp
import sys
import tempfile
from pathlib import Path

import numpy as np
from common import OUT, ROOT
from fuse import fuse

ap = argparse.ArgumentParser()
commands = ap.add_subparsers(dest="op", required=True)
tutor = commands.add_parser("tutor")
tutor.add_argument("utterance")
tutor.add_argument("--forget", action="store_true")
find = commands.add_parser("find")
find.add_argument("--hear", required=True)
find.add_argument("--see", required=True)
find.add_argument("--media", type=Path, help="Index a local video with audio instead of using the saved film index.")
find.add_argument("--index", type=Path, default=OUT)
find.add_argument("--weight", type=float, default=0.5, help="visual weight, 0 to 1")
route = commands.add_parser("route", help="Match words first, using video only to break ties")
route.add_argument("--hear", required=True)
route.add_argument("--see", required=True)
route.add_argument("--media", type=Path, help="Run on a short local video with English speech")
args = ap.parse_args()
if args.op == "tutor":
    from judge import judge

    cmd = ["node", str(ROOT / "handoff.mjs"), "--pipe"]
    if args.forget:
        cmd.append("--forget")
    record = json.loads(sp.check_output(cmd, text=True, input=" ".join(args.utterance.split()) + "\n"))
    p, n = judge(record["text"], record["note"])
    print(
        json.dumps(
            {
                "perception": record,
                "systemOne": {"choice": "Help" if p > 0.5 else "Wait", "help_share": p, "tokens": n},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    sys.exit()
query = [dict(hear=args.hear, see=args.see)]
if args.op == "route":
    with tempfile.TemporaryDirectory() as folder:
        cue = Path(folder) / "query.json"
        cue.write_text(json.dumps(query))
        env = dict(os.environ, CUES=str(cue))
        if args.media:
            if not args.media.is_file():
                ap.error("Pass a local video with speech")
            env.update(MEDIA=str(args.media.resolve()), OUTPUT=folder)
            sp.run([sys.executable, str(ROOT / "speech.py")], env=env, check=True)
        sp.run([sys.executable, str(ROOT / "route.py")], env=env, check=True)
    sys.exit()
if not 0 <= args.weight <= 1:
    ap.error("Weight must be between 0 and 1")
idx = args.index.resolve()
if args.media:
    if not args.media.is_file():
        ap.error("Pass a local media file with English speech and video")
    if idx == OUT or (idx.exists() and any(idx.iterdir())):
        ap.error("Use a new --index folder to preserve existing results")
    idx.mkdir(parents=True, exist_ok=True)
    cue = idx / "query.json"
    cue.write_text(json.dumps(query))
    env = dict(os.environ, MEDIA=str(args.media.resolve()), CUES=str(cue), OUTPUT=str(idx))
    for stage in ["speech.py", "vision.py"]:
        sp.run([sys.executable, str(ROOT / stage)], env=env, check=True)
data = dict(np.load(idx / "vectors.npz"))
rows = json.loads((idx / "speech.json").read_text())["rows"]
if not args.media:
    from clipstral import Clipstral

    clip = Clipstral()
    for k in ["hear", "see"]:
        data[k] = clip.encode_text([query[0][k]])
scores = fuse(rows, data, query)
a = scores["speech"][0]
v = scores["video"][0]
combined = (1 - args.weight) * a + args.weight * v
print(
    json.dumps(
        [
            dict(
                start=rows[i]["start"],
                end=rows[i]["end"],
                transcript=rows[i]["text"],
                speech_z=float(a[i]),
                video_z=float(v[i]),
                combined=float(combined[i]),
            )
            for i in np.argsort(-combined)[:5]
        ],
        indent=2,
    )
)
