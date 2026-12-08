"""Reproduction plumbing: stage parsing, vendor-neutral host labels, unbiased E6 option order."""

from __future__ import annotations

import collections

import pytest

from loopwork.arena.benchmark import SCENARIOS
from loopwork.hosts import detect_host
from loopwork.reproduce import ALL_STAGES, parse_stages


def test_parse_stages_canonical_order_and_validation() -> None:
    assert parse_stages("all") == ALL_STAGES
    assert parse_stages("e7,e0") == ("e0", "e7")
    with pytest.raises(ValueError):
        parse_stages("e9")


def test_host_label_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOPWORK_HOST", "modal-H100")
    assert detect_host() == "modal-H100"


def test_e6_gold_option_is_not_positionally_biased() -> None:
    slots = collections.Counter(list(sc.criteria).index(sc.gold_choice) for sc in SCENARIOS)
    n_opts = len(SCENARIOS[0].criteria)
    assert set(slots) == set(range(n_opts))
    assert max(slots.values()) - min(slots.values()) <= 1
