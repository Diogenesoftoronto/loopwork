"""Recompute the side demonstrations. The match records contain no gameplay assets."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from statistics import median

TRACE = Path(__file__).with_name("episodes.json.gz")
PLAYERS = ("loopwork-auto", "loopwork-k1", "loopwork-k3", "loopwork-k4")
ORDERS = ("42", "43", "44")


def match_summary(name, match):
    scores = [0] * 4
    last = 0
    for (_, player, other), (time, score) in zip(match["server_events"], match["score_history"], strict=True):
        if not 0 <= player < 4 or not 0 <= other < 4 or player == other or not last < time < match["clock_s"]:
            raise ValueError("Invalid match event")
        scores[player] += 1
        if scores != score:
            raise ValueError("Score disagrees with server events")
        last = time
    if set(match["players"]) != set(PLAYERS) or match["clock_s"] != 60:
        raise ValueError("Incomplete match")
    players = {}
    for pid, points in zip(PLAYERS, scores, strict=True):
        row = match["players"][pid]
        ts = row["latency_us"]
        d = row["passes"]
        letters = row["slot_letters"]
        if not ts or min(ts) <= 0 or len(d) != len(ts) or set(d) - set("1234"):
            raise ValueError("Missing decisions")
        if pid != PLAYERS[0] and set(d) != {pid[-1]}:
            raise ValueError("Unexpected fixed pass count")
        if (letters is not None) != (name == "q3dm1") or (
            letters is not None and (len(letters) != len(ts) or set(letters) - set("ABCDEF"))
        ):
            raise ValueError("Inconsistent menu records")
        players[pid] = {
            "score": points,
            "calls": len(ts),
            "median_ms": median(ts) / 1000,
            "four_pass": d.count("4"),
            "slot_counts": [letters.count(letter) for letter in "ABCDEF"] if letters is not None else None,
        }
    return players


def game_summary(name, records):
    rows = {}
    for policy in ("inkling", "rule"):
        runs = records[policy]
        if set(runs) != set(ORDERS):
            raise ValueError("Incomplete display orders")
        rows[policy] = {}
        for seed, game in runs.items():
            calls = game["choices"]
            model = policy == "inkling"
            if model:
                for c in calls:
                    if (
                        len(c["logits"]) != 3
                        or c["choice"] != max(range(3), key=c["logits"].__getitem__)
                        or c["ms"] <= 0
                    ):
                        raise ValueError("Inconsistent letter scores")
            if name == "underrun":
                success = game["online"] == 1
                if model and (
                    game["total"] != 9
                    or game["success"] != success
                    or sum(n for _, n in game["inputs"]) != game["tick"]
                    or [x["direction"] for x in calls] != [k for k, _ in game["inputs"] if k != "hold"]
                ):
                    raise ValueError("Reboot or clock mismatch")
            else:
                success = game["status"] == "solved"
                if (
                    success != (game["stage"] == 2)
                    or success != (game["solved_ticks"] > 0)
                    or game["frames"] != len(game["inputs"]) + 1
                ):
                    raise ValueError("Inconsistent board outcome")
                for c in calls:
                    drags = [i for i, move in enumerate(c["options"]) if isinstance(move, list)]
                    if (
                        not drags
                        or len(drags) != min(3, c["filtered"])
                        or c["filtered"] > c["legal"]
                        or (not model and c["choice"] != drags[0])
                    ):
                        raise ValueError("Invalid move menu")
            rows[policy][seed] = {
                "success": success,
                "decisions": len(calls),
                "cpu_s": sum(x["ms"] for x in calls) / 1000 if model else None,
                "ticks": game.get("tick"),
                "status": game.get("status"),
            }
    return rows


def summary(path=TRACE):
    raw = json.loads(gzip.decompress(path.read_bytes()))
    return {
        "deathmatch": {game: match_summary(game, raw["deathmatch"][game]) for game in ("q3dm1", "q3dm17")},
        **{game: game_summary(game, raw[game]) for game in ("underrun", "magnet_blocks")},
    }
