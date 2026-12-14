"""Audit the public RPC records and the closed-loop navigation experiments.

Run from Loopwork with 'python paper/serving.py'. To archive new runs, use
'python paper/serving.py --pack build/serving'. Only numerical observations
and public question identifiers are copied, never prompts or game assets.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "serving"
MODELS = ("base", "elastic", "decision")
GAMES = ("doom", "quake")
DEPTHS = (1, 2, 3, 4)
TRIALS = (42, 43, 44)
START_POSES = {"doom": [1056, -3616, 90], "quake": [656, 1906, 90]}
GOALS = {
    "doom": [[1056, -3024], [704, -3280], [1296, -3392]],
    "quake": [[656, 2300], [320, 2280], [992, 2280]],
}
METADATA = {
    "worker",
    "hardware",
    "weights_sha256",
    "revision",
    "torch",
    "padded",
    "arm",
    "start_ms",
    "transport",
    "node_version",
    "node_sha256",
    "ioquake3_sha256",
    "demo_sha256",
    "runtime_sha256",
}
# Time in nanoseconds for the two RPCs. Keep full precision for deadline checks.
RPC = (
    "id",
    "q",
    "repeat",
    "policy",
    "passes",
    "correct",
    "server_ms",
    "roundtrip_ns",
    "ping_server_ms",
    "ping_roundtrip_ns",
)
# x, y and yaw are the state after the action or at timeout. Applied timestamps
# are frame numbers in DOOM and integer microseconds from the start in Quake.
STEP = (
    "x",
    "y",
    "yaw",
    "clock",
    "elapsed_us",
    "request",
    "applied_at",
    "choice",
    "order",
    "ready_ns",
    "server_ns",
    "roundtrip_ns",
    "confidence_ppm",
)
START = ("x", "y", "yaw", "clock", "elapsed_us")


def encoded_pose(game: str, obs: dict) -> list:
    clock = obs["frame"] if game == "doom" else round(obs["game_s"] * 1e6)
    return [obs["x"], obs["y"], obs["yaw"], clock, round(obs["elapsed_s"] * 1e6)]


def pack_game(episode: dict, worker: str | None) -> dict:
    task = episode["task"]
    result = {
        k: episode[k] for k in ("task", "target", "goal", "radius", "seed", "policy", "max_hz", "seconds", "success")
    }
    result["initial"] = encoded_pose(task, episode["initial"])
    steps = []
    for row in episode["steps"]:
        if row.get("worker") != worker:
            raise ValueError("Worker changed in a live trial")
        applied = row.get("applied_frame") if task == "doom" else row.get("applied_s")
        if task == "quake" and applied is not None:
            applied = round(1e6 * applied)
        if (applied is None) != row["expired"] or row["applied"] != (None if row["expired"] else row["requested"]):
            raise ValueError("Inconsistent movement acknowledgement")
        steps.append(
            [
                *encoded_pose(task, row),
                row["requested"],
                applied,
                row.get("choice"),
                row["order"],
                row["ready_ns"],
                round(row["server_ms"] * 1e6) if worker else None,
                row.get("roundtrip_ns"),
                round(row["confidence"] * 1e6) if "confidence" in row else None,
            ]
        )
    result["steps"] = steps
    return result


def pack_file(source: Path, dest: Path) -> None:
    raw = json.loads(source.read_text())
    meta = {k: v for k, v in raw["meta"].items() if k in METADATA}
    worker = meta.get("worker")
    if source.name.startswith(("bench-", "code-")):
        if not all(r["worker"] == r["ping_worker"] == worker for r in raw["rows"]):
            raise ValueError("Worker changed in an RPC sweep")
        result = {"meta": meta, "columns": RPC, "rows": [[r[k] for k in RPC] for r in raw["rows"]]}
    else:
        result = {
            "meta": meta,
            "initial_columns": START,
            "step_columns": STEP,
            "rows": [pack_game(r, worker) for r in raw["rows"]],
        }
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    dest.write_bytes(gzip.compress(payload, mtime=0))


def read(name: str) -> dict:
    with gzip.open(ROOT / (name + ".json.gz"), "rt") as stream:
        return json.load(stream)


def valid_meta(meta: dict, arm: str, *, graph: bool):
    if arm == "controls":
        if meta != {"arm": "controls"}:
            raise ValueError("Unexpected baseline metadata")
        return
    stem = f"{arm}-42" if arm in {"fixed", "sampled"} else f"time-{arm}"
    if arm == "sampled":
        partial = json.loads((HERE / "controls/partial.json").read_text())
        expected = {
            "revision": partial["revision"],
            "hardware": "NVIDIA H200",
            "weights_sha256": partial["runs"][stem]["weights_sha256"],
        }
    else:
        expected = json.loads((HERE / f"controls/{stem}.json").read_text())
    if meta["arm"] != arm or meta["padded"] != (512 if graph else None):
        raise ValueError("Wrong arm or graph shape")
    if any(meta[key] != expected[key] for key in ("revision", "hardware", "weights_sha256")):
        raise ValueError("Different model, adapter or device")


def timing(samples) -> dict:
    a = np.asarray(samples, dtype=float)
    if not len(a) or not (np.isfinite(a) & (a >= 0)).all():
        raise ValueError("Expected finite nonnegative durations")
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p95": float(np.quantile(a, 0.95))}


def serving_sweep(task: str, arm: str) -> dict:
    raw = read(f"{task}-{arm}")
    valid_meta(raw["meta"], arm, graph=task == "bench")
    if tuple(raw["columns"]) != RPC:
        raise ValueError("Unexpected RPC format")
    games = task == "bench"
    if games:
        bench = json.loads((HERE / "results.json").read_text())["audit"]["sets"]["bench"]
        keys = [i for i, s in zip(bench["ids"], bench["suites"], strict=True) if s == "e7"]
        policies = DEPTHS
    else:
        keys = [(i, q) for i, q, _ in json.loads((HERE / "controls/timing_keys.json").read_text())["questions"]]
        policies = (3,) if arm == "base" else (2, 3, "2-3")
    n = 3 if games else 1
    if len(raw["rows"]) != len(keys) * len(policies) * n:
        raise ValueError("Incomplete serving benchmark")
    records = iter(raw["rows"])
    groups = defaultdict(list)
    rng = random.Random(0)
    for repeat in range(n):
        for key in keys:
            for p in rng.sample(policies, len(policies)):
                row = dict(zip(RPC, next(records), strict=True))
                if (
                    (row["id"] if games else (row["id"], row["q"])) != key
                    or row["repeat"] != repeat
                    or row["policy"] != p
                ):
                    raise ValueError("Unexpected request order")
                if type(row["correct"]) is not bool or row["passes"] not in ((2, 3) if p == "2-3" else (p,)):
                    raise ValueError("Invalid choice result")
                groups[str(p)].append(row)
    # The RPC log contains correctness and exit depths, not confidence or logits.
    # Pair each result with the local evaluation of the same input at the same padding.
    prefix = "graph" if games else "time"
    local = json.loads((HERE / f"controls/{prefix}-{arm}.json").read_text())
    if games:
        gold = [int(g) for g, s in zip(bench["gold"], bench["suites"], strict=True) if s == "e7"]
        if local["game_ids"] != keys:
            raise ValueError("Local graph evaluated different game prompts")
    stats: dict[str, dict] = {}
    for k, rows in sorted(groups.items()):
        if games:
            choices = local["scores"][k]["eager_choices"]
            reference = [int(c) == g for c, g in zip(choices, gold, strict=True)] * n
        else:
            reference = [bool(int(c)) for c in local["code"][k]["hits"]]
            if "".join(str(r["passes"]) for r in rows) != local["code"][k]["depth"]:
                raise ValueError("Remote and local code exit depths differ")
        if reference != [r["correct"] for r in rows]:
            raise ValueError("Remote and local correctness differ")
        ms = np.array([r["roundtrip_ns"] for r in rows]) / 1e6
        server = np.array([r["server_ms"] for r in rows])
        ping = np.array([r["ping_roundtrip_ns"] for r in rows]) / 1e6
        hits = np.array([r["correct"] for r in rows])
        stats[k] = {
            "n": len(rows),
            "right": int(hits.sum()),
            "within": int((ms * 12 <= 1000).sum()),
            "both": int(((ms * 12 <= 1000) & hits).sum()),
            "server_both": int(((server * 12 <= 1000) & hits).sum()),
            "return": timing(ms),
            "server": timing(server),
            "overhead": timing(ms - server),
            "ping": timing(ping),
        }
        if k == "2-3":
            diff = hits.astype(int) - np.array([r["correct"] for r in groups["3"]])
            stats[k].update(
                exits=sum(r["passes"] == 2 for r in rows), gains=int((diff == 1).sum()), losses=int((diff == -1).sum())
            )
    if not games and "2-3" in groups:
        a, b = (np.array([r["roundtrip_ns"] for r in groups[k]]) / 1e6 for k in ("3", "2-3"))
        repositories = json.loads((HERE / "results.json").read_text())["audit"]["sets"]["test_real"]["repo_order"]
        _, idx = np.unique(repositories, return_inverse=True)
        sums = np.bincount(idx, weights=a - b)
        counts = np.bincount(idx)
        draws = np.random.default_rng(0).integers(len(counts), size=(10000, len(counts)))
        changes = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        stats["2-3"].update(
            saved_ms=float(np.mean(a - b)),
            saving_pct=float(100 * (1 - b.mean() / a.mean())),
            faster_count=int((a > b).sum()),
            repo_interval_ms=np.quantile(changes, [0.025, 0.975]).tolist(),
        )
    return stats


def check_trial(r: dict):
    initial = r["initial"]
    task = r["task"]
    if r["radius"] != 56 or r["max_hz"] != 12 or r["seconds"] != 8 or not r["steps"]:
        raise ValueError("Unexpected live game protocol")
    order_rng = random.Random(f"orders/{task}/{r['target']}/{r['seed']}")
    if initial[:3] != START_POSES[task] or r["goal"] != GOALS[task][r["target"]]:
        raise ValueError("Waypoint changed")
    previous = initial[:3]
    blind = random.Random(f"actions/{task}/{r['target']}/{r['seed']}")
    prev = initial[3]
    elapsed = initial[4]
    scale = 35 if task == "doom" else 1e6
    steps = []
    for idx, raw in enumerate(r["steps"]):
        s = dict(zip(STEP, raw, strict=True))
        order = "".join(map(str, order_rng.sample(range(4), 4)))
        if s["order"] != order or s["request"] not in range(4) or s["ready_ns"] <= 0:
            raise ValueError("Movement order or timing mismatch")
        if r["policy"] in DEPTHS and (s["choice"] not in range(4) or int(order[s["choice"]]) != s["request"]):
            raise ValueError("Action differs from served choice")
        x, y, yaw = previous
        gx, gy = r["goal"]
        angle = (math.degrees(math.atan2(gy - y, gx - x)) - yaw + 180) % 360 - 180
        steer = 0 if abs(angle) < 15 else 1 if angle > 0 else 2
        controls = {"forward": 0, "random": blind.randrange(4), "steer": steer, "ping": steer}
        if r["policy"] in controls and s["request"] != controls[r["policy"]]:
            raise ValueError("Navigation control rule changed")
        if math.dist((x, y), r["goal"]) <= 56:
            raise ValueError("Movement after reaching the target")
        previous = s["x"], s["y"], s["yaw"]
        if r["policy"] in DEPTHS and not 250000 <= s["confidence_ppm"] <= 1_000_000:
            raise ValueError("Bad confidence for a four-way decision")
        if s["clock"] < prev or (s["applied_at"] is None and idx != len(r["steps"]) - 1):
            raise ValueError("Expired action or clocks out of order")
        if task == "doom" and s["applied_at"] is not None and not prev < s["applied_at"] <= s["clock"]:
            raise ValueError("Invalid DOOM action frame")
        if s["roundtrip_ns"] is not None and not 0 <= s["server_ns"] <= s["roundtrip_ns"] <= s["ready_ns"]:
            raise ValueError("Bad per-request timing")
        # DOOM records the scheduled simulation tick. Quake records a console echo.
        # Neither is a timestamp for a rendered frame on a display.
        if s["elapsed_us"] < elapsed or s["clock"] > 8 * scale:
            raise ValueError("Invalid game duration")
        if s["applied_at"] is not None:
            when = s["applied_at"] / scale
            if not elapsed / 1e6 <= when <= min(8, (s["elapsed_us"] + 1) / 1e6):
                raise ValueError("Input timestamp outside observation interval")
            s["input_ms"] = 1000 * (when - elapsed / 1e6)
            s["pose_to_input_ms"] = 1000 * (s["applied_at"] - prev) / scale
        elapsed = s["elapsed_us"]
        prev = s["clock"]
        steps.append(s)
    final = steps[-1]
    reached = math.dist((final["x"], final["y"]), r["goal"]) <= 56
    if reached != r["success"]:
        raise ValueError("Endpoint outside goal or uncounted success")
    if task == "doom" and (prev > 280 or (not reached and prev != 280)):
        raise ValueError("DOOM episode did not run to its declared endpoint")
    if task == "quake" and not reached and elapsed < 8_000_000:
        raise ValueError("Quake timeout before eight seconds")
    return steps


def navigation(name: str, task: str, arm: str, policies: tuple) -> dict:
    data = read(name)
    valid_meta(data["meta"], arm, graph=True)
    expected = "colocated" if name.startswith("colocated/") else "modal"
    if arm != "controls" and data["meta"]["transport"] != expected:
        raise ValueError("Unexpected game transport")
    if tuple(data["initial_columns"]) != START or tuple(data["step_columns"]) != STEP:
        raise ValueError("Wrong trajectory schema")
    grid = set(product(range(3), TRIALS, policies))
    groups = defaultdict(list)
    for r in data["rows"]:
        entry = r["target"], r["seed"], r["policy"]
        if r["task"] != task or entry not in grid:
            raise ValueError("Repeated or unexpected episode")
        grid.remove(entry)
        groups[str(r["policy"])].append((r, check_trial(r)))
    if grid:
        raise ValueError("Missing episodes")
    out: dict[str, dict] = {}
    for policy, trials in sorted(groups.items()):
        steps = [s for _, events in trials for s in events]
        successes = [e[-1]["clock"] / (35 if task == "doom" else 1e6) for r, e in trials if r["success"]]
        ready = np.array([s["ready_ns"] for s in steps]) / 1e6
        accepted = [s for s in steps if s["applied_at"] is not None]
        out[policy] = {
            "n": len(trials),
            "successes": len(successes),
            "by_target": [sum(r["target"] == i and r["success"] for r, _ in trials) for i in range(3)],
            "success_seconds": timing(successes) if successes else None,
            "queries": len(steps),
            "late": int((ready * 12 > 1000).sum()),
            "expired": sum(s["applied_at"] is None for s in steps),
            "ready": timing(ready),
            "input_event": "first_tick" if task == "doom" else "console_ack",
            "input_ms": timing([s["input_ms"] for s in accepted]),
            "input_within": sum(s["input_ms"] * 12 <= 1000 for s in accepted),
            "pose_to_input_ms": timing([s["pose_to_input_ms"] for s in accepted]),
            "requests_by_move": [sum(s["request"] == i for s in steps) for i in range(4)],
            "choices_by_position": [sum(s["choice"] == i for s in steps) for i in range(4)]
            if policy.isdigit()
            else None,
        }
        if steps[0]["roundtrip_ns"] is not None:
            server = np.array([s["server_ns"] for s in steps]) / 1e6
            trip = np.array([s["roundtrip_ns"] for s in steps]) / 1e6
            out[policy].update(server=timing(server), overhead=timing(trip - server), roundtrip=timing(trip))
    return out


def summary() -> dict:
    # Three interrupted sweeps have no complete per-call record. They are absent,
    # never counted as failures. All other parts of the matrix are mandatory.
    out = {
        "code": {arm: serving_sweep("code", arm) for arm in ("elastic", "decision")},
        "bench": {arm: serving_sweep("bench", arm) for arm in MODELS},
    }
    for task in GAMES:
        host_models = MODELS if task == "doom" else ("base", "elastic")
        extra = ("fixed", "sampled") if task == "doom" else ("fixed",)
        out[task] = {
            "controls": navigation(task + "-controls", task, "controls", ("forward", "random", "steer")),
            "ping": navigation("lag-" + task + "-base", task, "base", ("ping",))["ping"],
            "dialogue": {arm: navigation(f"colocated/{task}-{arm}", task, arm, DEPTHS) for arm in extra},
            "remote": {arm: navigation(f"{task}-{arm}", task, arm, DEPTHS) for arm in MODELS},
            "colocated": {arm: navigation(f"colocated/{task}-{arm}", task, arm, DEPTHS) for arm in host_models},
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    if args.pack:
        for path in args.pack.rglob("*.json"):
            pack_file(path, ROOT / path.relative_to(args.pack).with_suffix(".json.gz"))
    (HERE / "serving.json").write_text(json.dumps(summary(), indent=2, allow_nan=False) + "\n")
