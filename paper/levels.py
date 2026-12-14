"""Recompute the level and head-to-head demonstrations without loading a game or model."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paper.episodes import summary as episode_summary  # noqa: E402
from scripts.steering_student import fit, predict  # noqa: E402

STUDENTS = ("base-3", "elastic-3", "elastic-2", "decision-2")
TRACE = HERE / "levels.json.gz"


def read(path: Path):
    return json.loads(path.read_text())


def pack(root: Path):
    archive = {"doom": {}, "quake": {}, "local": {}}
    for name in (*STUDENTS, "scripted"):
        for ticks in (1, 3):
            prefix = "tick/" if ticks == 1 and name != "scripted" else ""
            stem = "scripted-3" if ticks == 3 and name == "scripted" else name
            data = read(root / "doom" / f"{prefix}{stem}.json")
            if data["repeat_tics"] != ticks:
                raise ValueError("Wrong control interval")
            archive["doom"][f"{name}/{ticks}"] = {
                "moves": [
                    [s["frame"], round(s["bearing"]) if name != "scripted" else s["bearing"], s["move"]]
                    for s in data["decisions"]
                ],
                "crossings": [d["frame"] for d in data["door_crossings"]],
                "events": [[e["frame"], e["kind"], e["waypoint"]] for e in data["events"]],
                "status": data["status"],
                "last": data["last_waypoint"],
            }
    for k in (2, 3):
        for i, where in enumerate(("regular", "swap"), 1):
            source = root / "quake" / f"students-{k}-12-{where}"
            archive["quake"][f"short-{k}-{i}"] = match(source)
        for i in (1, 2, 3):
            source = root / "quake" / f"series-{k}" / f"round-{i}"
            archive["quake"][f"long-{k}-{i}"] = match(source)
    for kind, prefix in (("action", ""), ("label", "classified/")):
        for seed in (42, 43, 44):
            data = read(root / "observer" / f"{prefix}local-{seed}.json")
            archive["local"][f"{kind}-{seed}"] = {
                "status": data["status"],
                "exit": data["exit_frame"],
                "last": data["last_waypoint"],
                "doors": [e["frame"] for e in data["door_crossings"]],
                "steps": len(data["decisions"]),
                "calls": [
                    {k: e[k] for k in ("frame", "label", "order", "logits", "choice", "ms", "tokens")}
                    for e in data["events"]
                    if e["kind"] == "landmark-choice"
                ],
            }
    TRACE.write_bytes(gzip.compress(json.dumps(archive, separators=(",", ":")).encode(), mtime=0))


def match(source):
    data = read(source / "match.json")
    if data["pickup"]["message"] not in (source / "server.log").read_text():
        raise ValueError("No server pickup")
    return {
        "names": data["names"],
        "hz": data["hz"],
        "seconds": data["duration_s"],
        "pickup": data["pickup"],
        "players": [
            {
                "slot": p["slot"],
                "start": p["poses"][0][1:],
                "moves": [[round(d["started_s"] * 1e6), round(d["bearing"]), d["action"]] for d in p["decisions"]],
            }
            for p in data["players"]
        ],
    }


def summary():
    data = json.loads(gzip.decompress(TRACE.read_bytes()))
    models = {name: fit(name[:-2], int(name[-1])) for name in STUDENTS}

    def verify(name, moves):
        prev = -1
        for ts, a, key in moves:
            if name == "scripted":
                expected = 0 if abs(a) < 15 else 1 if a > 0 else 2
            else:
                expected = predict(models[name], {"bearing": a})
            if expected != key or ts <= prev:
                raise ValueError("Steering command or time mismatch")
            prev = ts

    out = {"students": models, "doom": {}, "quake": {}, "local": {}}
    for key, r in data["doom"].items():
        verify(key.split("/")[0], r["moves"])
        exits = [frame for frame, what, _ in r["events"] if what == "exit-use"]
        if exits:
            if r["events"][-1][1] != "intermission" or r["status"] != "finished" or len(r["crossings"]) != 3:
                raise ValueError("Unverified DOOM transition")
        elif r["status"] != "waypoint-timeout":
            raise ValueError("Unexpected DOOM endpoint")
        out["doom"][key] = {
            "exit_s": exits[0] / 35 if exits else None,
            "last": r["last"],
            "decisions": len(r["moves"]),
            "doors": len(r["crossings"]),
        }
    for key, r in data["quake"].items():
        slots = []
        for name, p in zip(r["names"], r["players"], strict=True):
            verify(name, p["moves"])
            slots.append(p["slot"])
        slot = r["pickup"]["slot"]
        if (
            sorted(slots) != [0, 1]
            or r["pickup"]["message"] != f"Item: {slot} item_armor_body"
            or r["seconds"] != r["pickup"]["elapsed_s"]
        ):
            raise ValueError("Inconsistent pickup or slot assignment")
        out["quake"][key] = {
            "winner": r["names"][slots.index(slot)],
            "seconds": r["seconds"],
            "moves": sum(len(p["moves"]) for p in r["players"]),
        }
    for key, r in data["local"].items():
        rng = random.Random(int(key[-2:]))
        rows = r["calls"]
        for c in rows:
            if c["order"] != rng.sample(["continue", "use", "stop"], 3) or c["choice"] != max(
                range(3), key=c["logits"].__getitem__
            ):
                raise ValueError("Incorrect local choice")
        if (r["status"] == "finished") != (r["exit"] is not None) or (
            r["exit"] and (r["last"] != 18 or len(r["doors"]) != 3)
        ):
            raise ValueError("Inconsistent landmark outcome")
        durations = [c["ms"] for c in rows]
        out["local"][key] = {
            "last": r["last"],
            "status": r["status"],
            "exit_s": r["exit"] / 35 if r["exit"] else None,
            "calls": len(rows),
            "steps": r["steps"],
            "picks": [c["order"][c["choice"]] for c in rows],
            "uses": sum(c["order"][c["choice"]] == "use" for c in rows),
            "median_ms": statistics.median(durations),
            "total_s": sum(durations) / 1000,
        }
    if (len(out["doom"]), len(out["quake"]), len(out["local"])) != (10, 10, 6):
        raise ValueError("Incomplete level records")
    out.update(episode_summary())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path)
    args = p.parse_args()
    if args.pack:
        pack(args.pack)
    (HERE / "levels.json").write_text(json.dumps(summary(), indent=2, allow_nan=False) + "\n")
