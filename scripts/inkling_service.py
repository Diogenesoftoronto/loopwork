"""A single warmed Inkling worker. Exposes only choice queries to the benchmark process."""

from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

import torch
from control_eval import load
from eval_inkling import REVISION
from game_graphs import pad

from loopwork.clm.decision import Item, letter_logits, trunk
from loopwork.clm.early_exit import early_exit

SHAPE = 512
DEPTHS = (1, 2, 3, 4)


class Worker:
    @torch.inference_mode()
    def __init__(self, directory: Path, checkpoint: str, *, graphs: bool = False):
        self.worker = uuid4().hex[:12]
        self.model, self.tk, _, self.sha = load(directory / checkpoint if checkpoint else None, True)
        self.net = trunk(self.model)
        self.graphs = {}
        self.storage = torch.full((1, SHAPE), self.tk.bos, device="cuda", dtype=torch.long)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        if graphs:
            self.capture()
        for k in DEPTHS:
            self.choose(
                {
                    "prompt": "Choose a direction.\n\nQUESTION: Which way is north?\n",
                    "options": ["north", "east", "south", "west"],
                    "passes": k,
                    "graph": graphs,
                }
            )

    def forward(self, ids: torch.Tensor):
        return self.net(input_ids=ids, use_cache=False).last_hidden_state

    @torch.inference_mode()
    def capture(self):
        with torch.cuda.stream(self.stream):
            for k in DEPTHS:
                self.net.config.loop_num_passes = k
                for _ in range(3):
                    self.forward(self.storage)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.stream):
                    hidden = self.forward(self.storage)
                self.graphs[k] = graph, hidden

    @torch.inference_mode()
    def infer(self, prompt, options, policy, graph):
        depth = policy
        item = Item("", "", "", "", "", prompt, options, [], 0, [], False, False)
        enc = self.tk.encode(item)
        letters = self.tk.letter_ids[: len(options)]
        if graph:
            if policy not in self.graphs:
                raise ValueError("Uncaptured path")
            self.storage.copy_(pad(enc.ids, SHAPE, self.tk.bos))
            replay, hidden = self.graphs[policy]
            replay.replay()
            logits = letter_logits(self.model, hidden[:, len(enc.ids) - 1], letters)
        else:
            ids = torch.tensor([enc.ids], dtype=torch.long, device="cuda")
            if policy in ("1-3", "2-3"):
                logits, depth, _ = early_exit(self.model, ids, letters, look=int(policy[0]), threshold=0.9)
            else:
                self.net.config.loop_num_passes = depth
                logits = letter_logits(self.model, self.forward(ids)[:, -1], letters)
        confidence, choice = logits.softmax(-1).max(-1)
        return {"choice": int(choice), "confidence": float(confidence), "tokens": len(enc.ids), "passes": depth}

    def choose(self, payload):
        t0 = time.perf_counter_ns()
        result = {"worker": self.worker}
        if not payload.get("ping"):
            policy = payload["passes"]
            options, prompt = payload["options"], payload["prompt"]
            if policy not in (*DEPTHS, "1-3", "2-3") or not 2 <= len(options) <= 12:
                raise ValueError("Invalid request")
            with torch.cuda.stream(self.stream):
                result.update(self.infer(prompt, options, policy, payload.get("graph", False)))
                self.stream.synchronize()
        result["server_ms"] = (time.perf_counter_ns() - t0) / 1e6
        return result

    def metadata(self):
        return {
            "worker": self.worker,
            "hardware": torch.cuda.get_device_name(),
            "weights_sha256": self.sha,
            "revision": REVISION,
            "torch": str(torch.__version__),
            "padded": SHAPE if self.graphs else None,
        }
