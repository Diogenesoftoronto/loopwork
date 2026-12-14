"""Time synchronous private RPCs. The caller supplies a warmed worker's choose.remote.

The residual includes client and framework overhead, serialization, transport and queueing.
Each timed benchmark decision is followed by a no-op with the same input. Its latency is
a separate reference measurement, never subtracted from the decision's round trip.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path

RPC = Callable[[dict], dict]
Policy = int | str
# Same two snapshots as time_inkling.py. The client needs neither Torch nor model weights.
BENCH_SHA = "469d238702f843923570c81c7a2dad44ab97ad704f3af60cb518845e2419fe98"
ITEMS_SHA = "c415c667b7fb6ed8e019450b228593b603506ee928ec9926f9f79745edad6fed"
TIMINGS = ("worker", "roundtrip_ns", "roundtrip_ms", "server_ms", "residual_ms")


def call(rpc: RPC, payload: dict) -> dict:
    """Return a fresh response with unrounded client timings. RPC failures propagate."""
    start = time.perf_counter_ns()
    response = rpc(payload)
    elapsed = time.perf_counter_ns() - start
    server = response["server_ms"]
    if not math.isfinite(server) or server < 0:
        raise ValueError("Invalid server_ms")
    if not payload.get("ping"):
        choice = response["choice"]
        if type(choice) is not int or not 0 <= choice < len(payload["options"]):
            raise ValueError("Invalid zero-based choice")
        policy = payload["passes"]
        allowed = (int(policy[0]), 3) if policy in ("1-3", "2-3") else (policy,)
        if type(response["passes"]) is not int or response["passes"] not in allowed:
            raise ValueError("Returned depth disagrees with policy")
    ms = elapsed / 1e6
    return {**response, "roundtrip_ns": elapsed, "roundtrip_ms": ms, "residual_ms": ms - server}


def _read(data: str | Path, filename: str, sha: str) -> list[dict]:
    path = Path(data)
    raw = (path / filename if path.is_dir() else path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Expected pinned {filename}")
    return [json.loads(line) for line in raw.splitlines()]


def _sweep(
    rpc: RPC, items: list[dict], policies: Sequence[Policy], repeats: int, *, graph: bool, policy_seed: int
) -> list[dict]:
    if repeats < 1 or not policies or len(set(policies)) != len(policies):
        raise ValueError("Expected positive repeats and distinct policies")
    allowed = (1, 2, 3, 4) if graph else (1, 2, 3, 4, "1-3", "2-3")
    if any(p not in allowed or type(p) not in (str, int) for p in policies):
        raise ValueError("Unsupported policy for this execution mode")
    rng = random.Random(policy_seed)
    rows = []
    for repeat in range(repeats):
        for q in items:
            for policy in rng.sample(policies, len(policies)):
                payload = {"prompt": q["head"], "options": q["options"], "passes": policy, "ping": False}
                if graph:
                    payload["graph"] = True
                response = call(rpc, payload)
                ping = call(rpc, {**payload, "ping": True})
                # Allowlist the recorded fields so a response cannot echo the source text into a report.
                rows.append(
                    {
                        "id": q["id"],
                        "q": q["q"],
                        "repeat": repeat,
                        "policy": policy,
                        "passes": response["passes"],
                        "correct": response["choice"] == q["gold"],
                        **{k: response[k] for k in TIMINGS},
                        **{f"ping_{k}": ping[k] for k in TIMINGS},
                    }
                )
                if len(rows) == 1 or len(rows) % 100 == 0:
                    print(
                        len(rows),
                        "requests",
                        round(response["roundtrip_ms"], 1),
                        "ms, ping",
                        round(ping["roundtrip_ms"], 1),
                        flush=True,
                    )
    return rows


def bench_e7(
    rpc: RPC,
    data: str | Path,
    *,
    policies: Sequence[Policy] = (1, 2, 3, 4),
    repeats: int = 3,
    graph: bool = False,
    seed: int = 0,
) -> list[dict]:
    """Keep the 16 E7 prompts in their original order and randomize policies per prompt."""
    games = [q for q in _read(data, "items_bench.jsonl", BENCH_SHA) if q["family"] == "e7"]
    if len(games) != 16 or len({q["id"] for q in games}) != 16:
        raise ValueError("Expected 16 distinct E7 scenarios")
    return _sweep(rpc, games, policies, repeats, graph=graph, policy_seed=seed)


def bench_code(
    rpc: RPC,
    data: str | Path,
    *,
    policies: Sequence[Policy] = (2, 3, "2-3"),
    repeats: int = 1,
    limit: int = 400,
    seed: int = 42,
) -> list[dict]:
    """Use order 42 and shuffled policy calls as in time_inkling. For base, pass policies=(3,)."""
    if not 1 <= limit <= 400:
        raise ValueError("Expected a limit between 1 and 400")
    items = _read(data, "items_test_real.jsonl", ITEMS_SHA)
    if len(items) != 400 or len({(q["id"], q["q"]) for q in items}) != 400:
        raise ValueError("Expected 400 distinct code questions")
    items = items[:limit]
    for q in items:
        # Mirror eval_inkling.permute without importing the GPU-side model classes.
        order = list(range(len(q["options"])))
        random.Random(f"{seed}/{q['id']}/{q['q']}").shuffle(order)
        q["options"] = [q["options"][i] for i in order]
        q["gold"] = order.index(q["gold"])
    return _sweep(rpc, items, policies, repeats, graph=False, policy_seed=0)
