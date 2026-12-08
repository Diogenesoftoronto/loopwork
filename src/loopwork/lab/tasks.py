"""Synthetic System-1 task suite with on-demand fresh generators and strict train/eval hash splits.

Every item is a single-forward-pass, single-answer-token prompt ending in `<eq>`.
All tasks share a compact 128-token vocabulary so embeddings do not dominate small models.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

Split = Literal["train", "eval"]

VOCAB_SIZE = 128
PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
EQ_ID = 3
ARROW_ID = 4
QUERY_ID = 5
HOPS_ID = 6

TASK_TOKENS: dict[str, int] = {
    "modadd": 7,
    "khop4": 8,
    "parity": 9,
    "assoc": 10,
    "pattern": 11,
    "khop6": 12,
    "khop8": 13,
    "khop2": 14,
}

SPECIAL_NAMES: dict[int, str] = {
    PAD_ID: "<pad>",
    BOS_ID: "<bos>",
    SEP_ID: "|",
    EQ_ID: "=>",
    ARROW_ID: "->",
    QUERY_ID: "Q",
    HOPS_ID: "H",
}
TASK_ID_TO_NAME: dict[int, str] = {tid: f"[{name}]" for name, tid in TASK_TOKENS.items()}

NUM_OFFSET = 16  # 16..63 -> integers 0..47
SYM_OFFSET = 64  # 64..95 -> node symbols v0..v31
KEY_OFFSET = 96  # 96..111 -> keys k0..k15
VAL_OFFSET = 112  # 112..127 -> values w0..w15
MOD_P = 17

STANDARD_TASKS: tuple[str, ...] = ("modadd", "khop2", "parity", "assoc", "pattern")
ALL_TASKS: tuple[str, ...] = ("modadd", "khop2", "khop4", "khop6", "khop8", "parity", "assoc", "pattern")


@dataclass(slots=True, frozen=True)
class TaskSpec:
    name: str
    answer_start: int
    answer_count: int
    max_prompt_len: int

    @property
    def chance_acc(self) -> float:
        return 1.0 / self.answer_count

    @property
    def chance_loss(self) -> float:
        return math.log(self.answer_count)


TASK_SPECS: dict[str, TaskSpec] = {
    "modadd": TaskSpec("modadd", NUM_OFFSET, MOD_P, 7),
    "khop2": TaskSpec("khop2", SYM_OFFSET, 8, 16),
    "khop4": TaskSpec("khop4", SYM_OFFSET, 8, 16),
    "khop6": TaskSpec("khop6", SYM_OFFSET, 10, 18),
    "khop8": TaskSpec("khop8", SYM_OFFSET, 10, 18),
    "parity": TaskSpec("parity", NUM_OFFSET, 2, 15),
    "assoc": TaskSpec("assoc", VAL_OFFSET, 16, 20),
    "pattern": TaskSpec("pattern", NUM_OFFSET, MOD_P, 8),
}


def token_to_str(tok: int) -> str:
    if tok in SPECIAL_NAMES:
        out = SPECIAL_NAMES[tok]
    elif tok in TASK_ID_TO_NAME:
        out = TASK_ID_TO_NAME[tok]
    elif NUM_OFFSET <= tok < SYM_OFFSET:
        out = str(tok - NUM_OFFSET)
    elif SYM_OFFSET <= tok < KEY_OFFSET:
        out = f"v{tok - SYM_OFFSET}"
    elif KEY_OFFSET <= tok < VAL_OFFSET:
        out = f"k{tok - KEY_OFFSET}"
    elif VAL_OFFSET <= tok < VOCAB_SIZE:
        out = f"w{tok - VAL_OFFSET}"
    else:
        out = f"?{tok}"
    return out


def decode_tokens(tokens: Sequence[int]) -> str:
    return " ".join(token_to_str(t) for t in tokens if t != PAD_ID)


def _split_hash_mod(key_bytes: bytes, mod: int) -> int:
    digest = hashlib.blake2b(key_bytes, digest_size=8).digest()
    return int.from_bytes(digest, "little") % mod


def _shuffled_target(key_bytes: bytes, spec: TaskSpec, salt: bytes = b"deadfish-v1") -> int:
    digest = hashlib.blake2b(key_bytes + salt, digest_size=8).digest()
    return spec.answer_start + (int.from_bytes(digest, "little") % spec.answer_count)


def generate_item(
    task: str,
    rng: np.random.Generator,
    split: Split,
    *,
    shuffled_labels: bool = False,
) -> tuple[list[int], int, bytes]:
    """Generate one item strictly belonging to `split` (guaranteed zero train/eval overlap)."""
    spec = TASK_SPECS[task]
    task_tok = TASK_TOKENS[task]
    want_eval = split == "eval"

    while True:
        if task == "modadd":
            # 3-term modular addition (a + b + c) mod 17 (4,913 unique items; 20% strictly held out)
            nums = rng.integers(0, MOD_P, size=3)
            key = bytes(int(x) for x in nums)
            if (_split_hash_mod(key, 5) == 0) != want_eval:
                continue
            ans = int(nums.sum() % MOD_P)
            prompt = [BOS_ID, task_tok, *(NUM_OFFSET + int(x) for x in nums), EQ_ID]
            target = NUM_OFFSET + ans

        elif task.startswith("khop"):
            # Single Hamiltonian N-cycle (zero short cycles: guessing start or wrong hop gets 0%!)
            # Ordered table: [perm(0), ..., perm(N-1)] | H hops start  -> predict perm^hops(start) at start
            target_hops = int(task[4:])
            n_nodes = 8 if target_hops <= 4 else 10
            # On train for >=2 hops, mix 1..target_hops (50% target_hops, 50% shorter hops)
            # to seed 1-hop pointer lookup; eval ALWAYS evaluates exact target_hops!
            if not want_eval and target_hops >= 2 and rng.random() < 0.5:
                hops = int(rng.integers(1, target_hops))
            else:
                hops = target_hops
            cyc = rng.permutation(n_nodes)
            perm = np.empty(n_nodes, dtype=np.int64)
            for i in range(n_nodes):
                perm[cyc[i]] = cyc[(i + 1) % n_nodes]
            s_idx = int(rng.integers(0, n_nodes))
            start = int(cyc[s_idx])
            ans = int(cyc[(s_idx + hops) % n_nodes])
            key = bytes([hops, start]) + bytes(int(x) for x in perm)
            if (_split_hash_mod(key, 10) == 0) != want_eval:
                continue
            prompt = [
                BOS_ID,
                task_tok,
                *(SYM_OFFSET + int(perm[u]) for u in range(n_nodes)),
                SEP_ID,
                HOPS_ID,
                NUM_OFFSET + hops,
                SYM_OFFSET + start,
            ]
            target = SYM_OFFSET + ans

        elif task == "parity":
            # Variable-length 3..10 bitstrings; eval strictly on 6..10 bits (40% hash-disjoint -> ~790 fresh items)
            length = int(rng.integers(6, 11)) if want_eval else int(rng.integers(3, 11))
            bits = rng.integers(0, 2, size=length)
            key = bytes([length]) + bytes(int(b) for b in bits)
            if (_split_hash_mod(key, 5) < 2) != want_eval:
                continue
            ans = int(bits.sum() % 2)
            prompt = [BOS_ID, task_tok, *(NUM_OFFSET + int(b) for b in bits), EQ_ID]
            target = NUM_OFFSET + ans

        elif task == "assoc":
            # 5 key-value writes over 5 keys (with overwrites); predict latest value directly at query key
            n_writes = 5
            n_keys = 5
            n_vals = 16
            keys = rng.integers(0, n_keys, size=n_writes)
            vals = rng.integers(0, n_vals, size=n_writes)
            counts: dict[int, int] = {}
            latest: dict[int, int] = {}
            for k_i, v_i in zip(keys, vals, strict=True):
                ki, vi = int(k_i), int(v_i)
                counts[ki] = counts.get(ki, 0) + 1
                latest[ki] = vi
            overwritten = [k for k, c in counts.items() if c >= 2]
            if overwritten and rng.random() < 0.6:
                q_key = overwritten[int(rng.integers(0, len(overwritten)))]
            else:
                present = list(latest.keys())
                q_key = present[int(rng.integers(0, len(present)))]
            key = bytes([q_key]) + bytes(int(x) for x in keys) + bytes(int(x) for x in vals)
            if (_split_hash_mod(key, 10) == 0) != want_eval:
                continue
            prompt = [BOS_ID, task_tok]
            for k_i, v_i in zip(keys, vals, strict=True):
                prompt.extend((KEY_OFFSET + int(k_i), VAL_OFFSET + int(v_i)))
            prompt.extend((SEP_ID, KEY_OFFSET + q_key))
            target = VAL_OFFSET + latest[q_key]

        elif task == "pattern":
            # Alternating-stride progression mod 17: x1=x0+a, x2=x1+b, x3=x2+a -> predict x4=(x3+b) mod 17
            x0 = int(rng.integers(0, MOD_P))
            step_a = int(rng.integers(0, MOD_P))
            step_b = int(rng.integers(0, MOD_P))
            key = bytes([x0, step_a, step_b])
            if (_split_hash_mod(key, 5) == 0) != want_eval:
                continue
            x1 = (x0 + step_a) % MOD_P
            x2 = (x1 + step_b) % MOD_P
            x3 = (x2 + step_a) % MOD_P
            x4 = (x3 + step_b) % MOD_P
            prompt = [BOS_ID, task_tok, NUM_OFFSET + x0, NUM_OFFSET + x1, NUM_OFFSET + x2, NUM_OFFSET + x3, EQ_ID]
            target = NUM_OFFSET + x4

        else:
            msg = f"Unknown task: {task}"
            raise ValueError(msg)

        if shuffled_labels:
            target = _shuffled_target(key, spec)
        return prompt, target, key


def collate_items(items: Sequence[tuple[list[int], int]]) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad prompts and return (input_ids, eq_pos, targets)."""
    max_len = max(len(p) for p, _ in items)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    eq_pos = torch.empty(bsz, dtype=torch.long)
    targets = torch.empty(bsz, dtype=torch.long)
    for i, (prompt, target) in enumerate(items):
        length = len(prompt)
        input_ids[i, :length] = torch.tensor(prompt, dtype=torch.long)
        eq_pos[i] = length - 1
        targets[i] = target
    return input_ids, eq_pos, targets


class TaskDataset:
    """On-demand fresh generator or fixed unique finite dataset (eval & memorization control)."""

    def __init__(
        self,
        tasks: Sequence[str],
        split: Split,
        *,
        seed: int = 0,
        shuffled_labels: bool = False,
        fixed_size_per_task: int | None = None,
    ) -> None:
        self.tasks = tuple(tasks)
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.shuffled_labels = shuffled_labels
        self.fixed_size_per_task = fixed_size_per_task
        self._fixed_items: dict[str, list[tuple[list[int], int]]] | None = None
        self._fixed_keys: dict[str, set[bytes]] | None = None

        if fixed_size_per_task is not None:
            self._fixed_items = {}
            self._fixed_keys = {}
            for t in self.tasks:
                items: list[tuple[list[int], int]] = []
                keys: set[bytes] = set()
                attempts = 0
                max_attempts = fixed_size_per_task * 20
                while len(items) < fixed_size_per_task and attempts < max_attempts:
                    attempts += 1
                    p, y, k = generate_item(t, self.rng, split=self.split, shuffled_labels=self.shuffled_labels)
                    if k in keys:
                        continue
                    items.append((p, y))
                    keys.add(k)
                self._fixed_items[t] = items
                self._fixed_keys[t] = keys

    def sample_batch(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor, list[str]]:
        items: list[tuple[list[int], int]] = []
        task_names: list[str] = []
        n_tasks = len(self.tasks)

        if self._fixed_items is not None:
            for i in range(batch_size):
                t = self.tasks[i % n_tasks]
                pool = self._fixed_items[t]
                idx = int(self.rng.integers(0, len(pool)))
                items.append(pool[idx])
                task_names.append(t)
        else:
            for i in range(batch_size):
                t = self.tasks[i % n_tasks]
                p, y, _ = generate_item(t, self.rng, split=self.split, shuffled_labels=self.shuffled_labels)
                items.append((p, y))
                task_names.append(t)

        input_ids, eq_pos, targets = collate_items(items)
        return input_ids, eq_pos, targets, task_names

    def get_fixed_task_tensors(self, task: str) -> tuple[Tensor, Tensor, Tensor]:
        if self._fixed_items is None:
            raise RuntimeError("TaskDataset must be initialized with fixed_size_per_task")
        return collate_items(self._fixed_items[task])

    def get_fixed_keys(self, task: str) -> set[bytes]:
        if self._fixed_keys is None:
            raise RuntimeError("TaskDataset must be initialized with fixed_size_per_task")
        return self._fixed_keys[task]
