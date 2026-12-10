"""Replay of earlier training items, so new families do not erode skills we already trained.

These are the hand-written E4 decision training cases (tool routing, policy, abstention, rule
composition, game states): `loopwork.clm.inkling.train_items`. Their held-out counterparts are the
E6/E7/E8 suites, so replayed items are pinned to the train split and never generated for test.
Options are shuffled per draw so the original gold position (often the first) is not a cue.

General chat ability is replayed separately, at the SFT level, by keeping the original chat dataset
in the Halo `dataset` list (see `loopwork data export-sft` and configs/inkling2-mini-decision-mix.yaml).
"""

from __future__ import annotations

import functools
import random

from loopwork.data.schema import DecisionExample, Question, stable_id


@functools.cache
def _items() -> tuple[tuple[str, str, tuple[str, ...], int], ...]:
    from loopwork.clm.inkling import train_items  # lazy: pulls in torch

    return tuple((it.id, it.prompt, it.options, it.gold) for it in train_items())


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    item_id, prompt, options, gold = rng.choice(_items())
    order = list(range(len(options)))
    rng.shuffle(order)
    keys = [f"opt_{i}" for i in range(len(options))]
    crit = {keys[j]: options[i] for j, i in enumerate(order)}
    q = Question("decision", "choice", "Which action is best?", keys[order.index(gold)], crit)
    meta = {"source": item_id, "split": "train"}
    return [
        DecisionExample(
            stable_id("replay", item_id, order),
            "replay",
            "replay.e4",
            prompt,
            (q,),
            difficulty,
            f"replay:{item_id}",
            meta,
        )
    ]
