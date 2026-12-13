"""E9 decision-study plumbing: items, exact option spans, head initialisation, metrics."""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from loopwork.clm import decision as d  # noqa: E402
from loopwork.data.mix import FAMILIES  # noqa: E402
from loopwork.evals.tiny import CharTokenizer  # noqa: E402


def _examples():
    rng = random.Random(0)
    return [ex for fam in ("tabular", "logic", "code") for ex in FAMILIES[fam](rng, 2)]


def test_items_targets_are_distributions_and_gold_matches_answer():
    items = [it for ex in _examples() for it in d.items_from_example(ex, "train")]
    assert items
    for it in items:
        assert len(it.options) == len(it.keys) == len(it.target)
        assert abs(sum(it.target) - 1.0) < 1e-6
        assert 0 <= it.gold < len(it.options)
        if not it.exact:
            assert it.target[it.gold] == 1.0
    assert any(it.exact for it in items)  # tabular / logic carry exact targets
    assert any(it.noul for it in items)


def test_option_spans_cover_exactly_the_option_tokens():
    tk = d.Tok.make(CharTokenizer(), max_len=400)
    it = next(it for ex in _examples() for it in d.items_from_example(ex, "x") if not it.noul)
    enc = tk.encode(it)
    assert len(enc.ids) <= 400
    assert enc.ids[0] == tk.bos
    for i, (s, t) in enumerate(enc.spans):
        want = CharTokenizer()(f"{d.LETTERS[i]}. {it.options[i]}\n")["input_ids"]
        assert enc.ids[s:t] == want[: t - s]
    tail = CharTokenizer()("Answer with one letter.\nAnswer:")["input_ids"]
    assert enc.ids[-len(tail) :] == tail


def test_fresh_head_reproduces_the_lm_letter_distribution():
    torch.manual_seed(0)
    head = d.SpanHead(16).eval()
    final, opts = torch.randn(3, 16), torch.randn(3, 4, 16)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    letters = torch.randn(3, 4)
    p_head = torch.softmax(head(final, opts, mask, letters), -1)
    p_lm = torch.softmax(letters.masked_fill(~mask, -1e4), -1)
    assert torch.allclose(p_head, p_lm, atol=1e-5)
    assert float(p_head[2, 2:].sum().detach()) < 1e-6


def test_head_fit_learns_a_planted_signal_and_beats_the_prior():
    g = torch.Generator().manual_seed(0)
    n, c, h = 400, 3, 8
    gold = torch.randint(0, c, (n,), generator=g)
    opts = torch.randn(n, c, h, generator=g)
    opts[torch.arange(n), gold, 0] += 3.0  # the gold option carries a visible feature
    feats = d.Features(
        torch.randn(n, h, generator=g),
        opts,
        torch.ones(n, c, dtype=torch.bool),
        torch.zeros(n, c),
        torch.nn.functional.one_hot(gold, c).float(),
        gold,
    )
    tr, va = feats.take(torch.arange(300)), feats.take(torch.arange(300, n))
    head, fit = d.fit_head(tr, va, lr=3e-3, wd=0.01, steps=300, bs=64)
    assert fit.val_nll < 0.6 < float(torch.log(torch.tensor(3.0)))
    acc = (d.head_logits(head, va).argmax(-1) == va.gold).float().mean()
    assert float(acc) > 0.85


def test_summarize_matches_hand_computed_metrics():
    it = d.Item("e", "q", "s", "fam", "t", "h", ["a", "b"], ["1", "0"], 0, [1.0, 0.0], False, True)
    out = d.summarize([it, it], torch.tensor([[0.8, 0.2], [0.4, 0.6]]))
    s = out["s"]
    assert s["acc"] == pytest.approx(0.5)
    assert s["brier"] == pytest.approx(((0.2**2 + 0.2**2) + (0.6**2 + 0.6**2)) / 2)
    rows = d.probs_rows([it], torch.tensor([[0.8, 0.2]]))
    assert rows == [{"id": "e", "q": "q", "p": pytest.approx(0.8)}]


def test_cat_pad_aligns_option_dimension():
    a, b = torch.ones(2, 3), torch.ones(1, 5)
    out = d._cat_pad([a, b], "letters")
    assert out.shape == (3, 5)
    assert float(out[0, 4]) == -1e4


def test_sensitive_filter_catches_credentials_but_not_ordinary_code():
    from loopwork.data.schema import DecisionExample, Question

    def ex(state: str) -> DecisionExample:
        q = Question("q", "choice", "pick", "a", {"a": "x", "b": "y"})
        return DecisionExample("e", "realcode", "real.masked", state, (q,), 1, "g")

    for bad in (
        'API_KEY = "abcd1234efgh5678"',
        "token: 'sk-abcdefghijklmnopqrstuv'",
        "contact someone@example.org",
        "key = Zm9vYmFyYmF6cXV4MTIzNDU2Nzg5MGFiY2RlZg==",
    ):
        assert d.looks_sensitive(ex(bad)), bad
    for ok in (
        "token = os.environ['HF_TOKEN']",
        "def count_tokens(self, text: str) -> int:",
        "path = 'src/loopwork/clm/decision_heads_and_more_long_names.py'",
    ):
        assert not d.looks_sensitive(ex(ok)), ok
