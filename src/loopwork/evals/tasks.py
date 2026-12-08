"""System-1 eval tasks: answers that come out of a single forward pass (no CoT, no sampling).

Two item kinds:
  * `McItem`    - pick the choice with the highest log-likelihood given the context;
  * `ExactItem` - correct iff every target token is the argmax (== greedy decoding of the target).

Generated tasks take a seed, so the judges (and our fresh-item checks) can redraw unseen items.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True, frozen=True)
class McItem:
    ctx: str
    choices: tuple[str, ...]
    label: int


@dataclass(slots=True, frozen=True)
class ExactItem:
    ctx: str
    target: str


Item = McItem | ExactItem


@dataclass(slots=True, frozen=True)
class Task:
    name: str
    items: tuple[Item, ...]
    chance: float

    @property
    def is_mc(self) -> bool:
        return isinstance(self.items[0], McItem)


def _sample(ds: Any, n: int, rng: random.Random) -> list[dict[str, Any]]:
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    return [ds[i] for i in idx[:n]]


# --- benchmark-backed tasks (HF datasets; imported lazily) ----------------------------------------
def mmlu(n: int, rng: random.Random) -> Task:
    from datasets import load_dataset

    items = []
    for r in _sample(load_dataset("cais/mmlu", "all", split="test"), n, rng):
        opts = "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", r["choices"], strict=True))
        subject = r["subject"].replace("_", " ")
        ctx = f"The following is a multiple choice question about {subject}.\n\n{r['question']}\n{opts}\nAnswer:"
        items.append(McItem(ctx, (" A", " B", " C", " D"), int(r["answer"])))
    return Task("mmlu", tuple(items), 0.25)


def arc(cfg: str) -> Callable[[int, random.Random], Task]:
    def build(n: int, rng: random.Random) -> Task:
        from datasets import load_dataset

        items = []
        for r in _sample(load_dataset("allenai/ai2_arc", cfg, split="test"), n, rng):
            labels = r["choices"]["label"]
            if r["answerKey"] in labels:
                choices = tuple(" " + t for t in r["choices"]["text"])
                items.append(McItem(f"Question: {r['question']}\nAnswer:", choices, labels.index(r["answerKey"])))
        return Task("arc_" + cfg.split("-")[1].lower(), tuple(items), 0.25)

    return build


def hellaswag(n: int, rng: random.Random) -> Task:
    from datasets import load_dataset

    rows = _sample(load_dataset("Rowan/hellaswag", split="validation"), n, rng)
    items = tuple(McItem(r["ctx"], tuple(" " + e for e in r["endings"]), int(r["label"])) for r in rows)
    return Task("hellaswag", items, 0.25)


def lambada(n: int, rng: random.Random) -> Task:
    from datasets import load_dataset

    items = []
    for r in _sample(load_dataset("EleutherAI/lambada_openai", "en", split="test"), n, rng):
        ctx, last = r["text"].rsplit(" ", 1)
        items.append(ExactItem(ctx, " " + last))
    return Task("lambada", tuple(items), 0.0)


# --- generated arithmetic (fresh items on demand) ------------------------------------------------
def arithmetic(name: str, op: Callable[[random.Random], tuple[str, int]], shots: int = 3):
    def build(n: int, rng: random.Random) -> Task:
        items = []
        for _ in range(n):
            demo = [f"Q: {q}\nA: {a}" for q, a in (op(rng) for _ in range(shots))]
            q, a = op(rng)
            items.append(ExactItem("\n\n".join(demo) + f"\n\nQ: {q}\nA:", f" {a}"))
        return Task(name, tuple(items), 0.0)

    return build


def _add(lo: int, hi: int) -> Callable[[random.Random], tuple[str, int]]:
    def op(rng: random.Random) -> tuple[str, int]:
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        return f"{a}+{b}=", a + b

    return op


def _mul_2x1(rng: random.Random) -> tuple[str, int]:
    a, b = rng.randint(10, 99), rng.randint(2, 9)
    return f"{a}*{b}=", a * b


REGISTRY: dict[str, Callable[[int, random.Random], Task]] = {
    "mmlu": mmlu,
    "arc_easy": arc("ARC-Easy"),
    "arc_challenge": arc("ARC-Challenge"),
    "hellaswag": hellaswag,
    "lambada": lambada,
    "add_2d": arithmetic("add_2d", _add(10, 99)),
    "add_3d": arithmetic("add_3d", _add(100, 999)),
    "mul_2dx1d": arithmetic("mul_2dx1d", _mul_2x1),
}


def build_tasks(names: list[str] | None = None, *, n: int, seed: int = 0) -> list[Task]:
    """Each task gets its own RNG stream, so adding a task never changes another's items."""
    return [REGISTRY[name](n, random.Random(f"{seed}:{name}")) for name in (names or list(REGISTRY))]
