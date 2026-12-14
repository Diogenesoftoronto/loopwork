"""Time one decision at a time, from a prompt and options to a selected letter.

Run in the stock Hopper 1.3.0 image. Each adaptive path is a real conditional
forward, including the CPU/GPU synchronization needed to decide whether to exit.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from control_eval import load, public_questions
from eval_inkling import ITEMS_SHA, REVISION, digest, permute

from loopwork.clm.decision import Item, letter_logits, trunk
from loopwork.clm.early_exit import early_exit

BENCH_SHA = "469d238702f843923570c81c7a2dad44ab97ad704f3af60cb518845e2419fe98"
THRESHOLD = 0.9
ORDER = 42
REPEATS = 5


@torch.inference_mode()
def benchmark(data: Path, checkpoint: Path | None, offline: bool) -> dict:
    questions = [permute(q, ORDER) for q in public_questions(data / "items_test_real.jsonl")]
    bench = data / "items_bench.jsonl"
    if digest(bench) != BENCH_SHA:
        raise ValueError("Expected original E7 scenarios")
    games = [q for line in bench.read_text().splitlines() if (q := Item.from_json(line)).family == "e7"]
    if len(games) != 16:
        raise ValueError("Expected 16 E7 scenarios")
    model, tk, _, sha = load(checkpoint, offline)
    net = trunk(model)
    device = next(model.parameters()).device
    policies = ["1", "2", "3", "4"]
    if checkpoint is not None:
        policies.extend(("1-3", "2-3"))

    def decide(item: Item, policy: str):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        enc = tk.encode(item)
        ids = torch.tensor([enc.ids], dtype=torch.long, device=device)
        letters = tk.letter_ids[: len(enc.spans)]
        if "-" in policy:
            logits, depth, _ = early_exit(model, ids, letters, look=int(policy[0]), threshold=THRESHOLD)
        else:
            depth = int(policy)
            net.config.loop_num_passes = depth
            hidden = net(input_ids=ids, use_cache=False).last_hidden_state
            logits = letter_logits(model, hidden[:, -1], letters)
        answer = int(logits.argmax(-1).item())
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - t0) / 1e6
        return answer, depth, round(ms, 3)

    def sweep(items: list[Item]):
        rng = random.Random(0)
        rows: dict[str, dict] = {p: {"ms": [], "depth": "", "hits": "", "choices": ""} for p in policies}
        for i, item in enumerate(items):
            for p in rng.sample(policies, len(policies)):
                choice, depth, ms = decide(item, p)
                r = rows[p]
                r["ms"].append(ms)
                r["depth"] += str(depth)
                r["hits"] += str(int(choice == item.gold))
                r["choices"] += "0123456789abcdef"[choice]
            if i % 50 == 0:
                print(i, {p: row["ms"][-1] for p, row in rows.items()}, flush=True)
        return rows

    # Warm all paths with a short scenario and the longest code question.
    for item in (games[0], max(questions, key=lambda q: len(tk.encode(q).ids))):
        for p in policies:
            decide(item, p)
    return dict(
        revision=REVISION,
        hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        items_sha256=ITEMS_SHA,
        bench_sha256=BENCH_SHA,
        weights_sha256=sha,
        order_seed=ORDER,
        threshold=THRESHOLD,
        game_ids=[q.id for q in games],
        repeats=REPEATS,
        games=sweep(games * REPEATS),
        code=sweep(questions),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.out.write_text(json.dumps(benchmark(args.data, args.checkpoint, args.offline), indent=2) + "\n")
