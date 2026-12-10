"""Family registry and a deterministic, split-aware mixer."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

from loopwork.data import codebase, haystack, hf, logic, mathgen, ptree, realcode, replay, selfsup, structure, tabular
from loopwork.data.schema import DecisionExample, Split

Generator = Callable[[random.Random, int], list[DecisionExample]]

FAMILIES: dict[str, Generator] = {
    "code": codebase.generate,
    "tabular": tabular.generate_table,
    "forecast": tabular.generate_series,
    "math": mathgen.generate,
    "text": selfsup.generate,
    "hay": haystack.generate,
    "struct": structure.generate,
    "logic": logic.generate,
    "ptree": ptree.generate,
    "hf": hf.generate,  # real datasets (`loopwork data fetch-hf`); official test splits via SPLIT_GENERATORS
    "replay": replay.generate,
    "realcode": realcode.generate,  # held-out only: never in a train mix
}
TRAIN_ONLY = {"replay"}
# families whose train and test examples come from different generators (pinned source splits)
SPLIT_GENERATORS: dict[str, dict[str, Generator]] = {"hf": {"train": hf.generate, "test": hf.generate_test}}
TEST_ONLY = {"realcode"}
# Every family in every batch (interleaved below) is the first defence against forgetting; `replay`
# keeps the earlier hand-written decision items in the stream.
DEFAULT_WEIGHTS: dict[str, float] = {
    "code": 0.17,
    "hay": 0.11,
    "struct": 0.08,
    "logic": 0.09,
    "ptree": 0.08,
    "tabular": 0.07,
    "forecast": 0.07,
    "math": 0.09,
    "text": 0.07,
    "hf": 0.10,
    "replay": 0.07,
}


def iter_examples(
    n: int,
    *,
    split: Split,
    seed: int = 0,
    weights: Mapping[str, float] | None = None,
    difficulties: Sequence[int] = (1, 2, 3, 4, 5),
) -> Iterator[DecisionExample]:
    """Yield `n` examples of one split, mixing families by weight (counted per example).

    Deterministic in (seed, weights, difficulties). Each generator call gets its own RNG seeded from
    (seed, family, call index), so adding a family does not reshuffle the others' streams. Examples
    whose group hashes to the other split are dropped, so train and test never share a source.
    """
    w = dict(weights or DEFAULT_WEIGHTS)
    unknown = set(w) - set(FAMILIES)
    if unknown:
        raise ValueError(f"unknown families {sorted(unknown)}; have {sorted(FAMILIES)}")
    if split == "train" and TEST_ONLY & {f for f in w if w[f] > 0}:
        raise ValueError(f"{sorted(TEST_ONLY)} are held-out families; they cannot be in a train mix")
    fams = [f for f in w if w[f] > 0 and not (split == "test" and f in TRAIN_ONLY)]
    if not fams:
        raise ValueError(f"no families left for split {split!r}")
    made: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    picker = random.Random(f"loopwork-mix:{seed}")
    emitted = 0
    seen: set[str] = set()  # the same problem can be drawn twice (e.g. a small math item): emit once
    while emitted < n:
        # pick the family furthest below its share so far (smooth, deterministic interleaving)
        total = sum(made.values()) or 1
        fam = min(fams, key=lambda f: (made[f] / total - w[f] / sum(w[g] for g in fams), picker.random()))
        rng = random.Random(f"loopwork-data:{seed}:{fam}:{calls[fam]}")
        calls[fam] += 1
        if calls[fam] > 200 * (n + 10):
            raise RuntimeError(f"family {fam} is not producing {split} examples")
        gen = SPLIT_GENERATORS.get(fam, {}).get(split, FAMILIES[fam])
        for ex in gen(rng, rng.choice(list(difficulties))):
            if ex.split != split or ex.id in seen:
                continue
            seen.add(ex.id)
            made[fam] += 1
            yield ex
            emitted += 1
            if emitted >= n:
                return


def summarize(examples: Iterable[DecisionExample]) -> dict[str, object]:
    by_task: Counter[str] = Counter()
    by_diff: Counter[int] = Counter()
    soft = 0
    cannot = 0
    chars = 0
    total = 0
    for ex in examples:
        total += 1
        by_task[ex.task] += 1
        by_diff[ex.difficulty] += 1
        chars += len(ex.state)
        soft += any(q.target is not None and q.type == "choice" for q in ex.questions)
        cannot += any(q.answer == "cannot_tell" for q in ex.questions)
    return {
        "examples": total,
        "by_task": dict(sorted(by_task.items())),
        "by_difficulty": dict(sorted(by_diff.items())),
        "with_soft_choice_target": soft,
        "cannot_tell_answers": cannot,
        "mean_state_chars": round(chars / max(total, 1)),
    }
