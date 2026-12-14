"""Batch-one replay of the 16 E7 game prompts with CUDA graphs in Halo 1.3.0.

Time tokenization through the selected letter, including the input copy and synchronization.
A graph only captures the network, never a choice or a particular item's answer position.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from control_eval import load
from eval_inkling import REVISION, digest
from time_inkling import BENCH_SHA, REPEATS

from loopwork.clm.decision import Item, letter_logits, trunk


def pad(ids: list[int], length: int, fill: int) -> torch.Tensor:
    if len(ids) > length:
        raise ValueError("Prompt exceeds captured length")
    return torch.tensor([ids + [fill] * (length - len(ids))], dtype=torch.long)


@torch.inference_mode()
def benchmark(bench: Path, checkpoint: Path | None, offline: bool) -> dict:
    if digest(bench) != BENCH_SHA:
        raise ValueError("Expected original game scenarios")
    games = [q for line in bench.read_text().splitlines() if (q := Item.from_json(line)).family == "e7"]
    if len(games) != 16 or any(len(g.options) != 4 for g in games):
        raise ValueError("Expected 16 four-choice E7 prompts")
    model, tk, _, sha = load(checkpoint, offline)
    net = trunk(model)
    lengths = [len(tk.encode(q).ids) for q in games]
    # One fixed shape, rounded up to the next 32 tokens, no truncation.
    length = 32 * ((max(lengths) + 31) // 32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    print("lengths", lengths, "padded", length, "experts", net.config._experts_implementation, flush=True)
    storage = pad(tk.encode(games[0]).ids, length, tk.bos).cuda()
    captures = {}

    def forward():
        return net(input_ids=storage, use_cache=False).last_hidden_state

    def decide(item: Item, k: int, *, replay: bool):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        enc = tk.encode(item)
        storage.copy_(pad(enc.ids, length, tk.bos))
        if replay:
            graph, hidden = captures[k]
            graph.replay()
        else:
            net.config.loop_num_passes = k
            hidden = forward()
        logits = letter_logits(model, hidden[:, len(enc.ids) - 1], tk.letter_ids[:4])
        choice = int(logits.argmax(-1).item())
        torch.cuda.synchronize()
        return choice, round((time.perf_counter_ns() - start) / 1e6, 3)

    depths = (1, 2, 3, 4)
    with torch.cuda.stream(stream):
        for k in depths:
            net.config.loop_num_passes = k
            for _ in range(3):
                forward()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = forward()
            captures[k] = (graph, output)
            decide(games[0], k, replay=True)
            print("captured", k, flush=True)
        rng = random.Random(0)
        rows: dict[str, dict] = {str(k): {"choices": "", "ms": [], "eager_choices": "", "eager_ms": []} for k in depths}
        for i, item in enumerate(games * REPEATS):
            for k in rng.sample(depths, len(depths)):
                row = rows[str(k)]
                if i < len(games):
                    eager, ms = decide(item, k, replay=False)
                    row["eager_choices"] += str(eager)
                    row["eager_ms"].append(ms)
                pred, ms = decide(item, k, replay=True)
                row["choices"] += str(pred)
                row["ms"].append(ms)
            if i % 16 == 0:
                print(i, {k: r["ms"][-1] for k, r in rows.items()}, flush=True)
    return dict(
        revision=REVISION,
        hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        bench_sha256=BENCH_SHA,
        weights_sha256=sha,
        repeats=REPEATS,
        game_ids=[q.id for q in games],
        tokens=lengths,
        padded=length,
        scores=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(benchmark(args.data / "items_bench.jsonl", args.checkpoint, args.offline), indent=2) + "\n"
    )
