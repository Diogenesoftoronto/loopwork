"""Synthetic decision data: labels are right, splits never leak, the scorer's reference points hold."""

from __future__ import annotations

import math
import random
import re

import pytest

from loopwork.data import codebase, mathgen, realcode, tabular
from loopwork.data.metrics import baseline_predictions, score
from loopwork.data.mix import FAMILIES, iter_examples
from loopwork.data.schema import CANNOT_TELL, DecisionExample


def _check_well_formed(ex: DecisionExample) -> None:
    assert ex.state and ex.questions and 1 <= ex.difficulty <= 5
    for q in ex.questions:
        if q.type == "choice":
            assert isinstance(q.criteria, dict) and str(q.answer) in q.criteria
            assert len(set(q.criteria.values())) == len(q.criteria), "duplicate option texts"
            if q.target is not None:
                assert isinstance(q.target, dict) and set(q.target) == set(q.criteria)
                assert math.isclose(sum(q.target.values()), 1.0, abs_tol=1e-4)
        elif q.type == "noul":
            assert float(q.answer) in (0.0, 1.0)
            assert q.target is None or 0.0 <= float(q.target) <= 1.0  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("family", [f for f in FAMILIES if f != "realcode"])
def test_every_family_well_formed_and_round_trips(family: str) -> None:
    rng = random.Random(7)
    seen = 0
    for d in range(1, 6):
        for _ in range(8):
            for ex in FAMILIES[family](rng, d):
                _check_well_formed(ex)
                assert DecisionExample.from_json(ex.to_json()) == ex
                for q in ex.questions:
                    prompt, completion = ex.render(q)
                    assert prompt and completion
                seen += 1
    assert seen > 10


def _flat_source(state: str) -> str:
    """The code files of a rendered codebase, relative imports dropped, ready to exec."""
    chunks = re.split(r"^=== (.+?) ===.*$", state, flags=re.M)
    src = []
    for path, body in zip(chunks[1::2], chunks[2::2], strict=True):
        if path.endswith(".py") and "/tests/" not in path and "proposed change" not in path:
            src.append("\n".join(ln for ln in body.splitlines() if not ln.startswith("from .")))
    return "\n\n".join(src)


def test_code_eval_answer_matches_executing_the_rendered_state() -> None:
    """End to end: run the code exactly as the model sees it and compare with the label."""
    checked = 0
    for seed in range(40):
        rng = random.Random(seed)
        cb = codebase.make_codebase(rng, 5)
        res = codebase.task_eval(cb, rng, 5)  # difficulty 5: nothing masked
        assert res is not None
        state, (q,), meta = res
        if q.answer == CANNOT_TELL:
            assert meta["hidden"] and "(contents not shown)" in state
            continue
        ns: dict = {"__builtins__": {}}
        exec(_flat_source(state), ns)
        call = re.search(r"`(\w+)\((\d+), (\d+)\)`", q.instructions)
        assert call
        value = ns[call[1]](int(call[2]), int(call[3]))
        assert q.answer == f"returns_{value}"
        checked += 1
    assert checked >= 25


def test_code_test_label_matches_execution() -> None:
    for seed in range(30):
        rng = random.Random(seed)
        cb = codebase.make_codebase(rng, 5)
        res = codebase.task_test(cb, rng, 5)
        assert res is not None
        state, (q,), _ = res
        ns: dict = {"__builtins__": {}}
        exec(_flat_source(state), ns)
        m = re.search(r"assert (\w+)\((\d+), (\d+)\) == (\d+)", state)
        assert m
        assert float(ns[m[1]](int(m[2]), int(m[3])) == int(m[4])) == q.answer


def test_code_masked_has_exactly_one_line_that_passes() -> None:
    for seed in range(30):
        rng = random.Random(seed)
        cb = codebase.make_codebase(rng, 3)
        res = codebase.task_masked(cb, rng, 3)
        if res is None:
            continue
        state, (q,), meta = res
        f = meta["function"]
        asserts = re.findall(rf"assert {f}\((\d+), (\d+)\) == (\d+)", state)
        passing = []
        assert isinstance(q.criteria, dict)
        for key, text in q.criteria.items():
            line = text.strip("`")
            src = _flat_source(cb.render())  # full, unmasked code
            masked_fn = re.search(rf"def {f}\(x, y\):\n(?:    .*\n?)+", state)
            assert masked_fn
            candidate = masked_fn[0].replace("<MASK>", line)
            ns: dict = {"__builtins__": {}}
            exec(src + "\n\n" + candidate, ns)
            if all(ns[f](int(a), int(b)) == int(v) for a, b, v in asserts):
                passing.append(key)
        assert passing == [q.answer]


def test_code_change_label_is_exhaustively_checked() -> None:
    for seed in range(20):
        rng = random.Random(seed)
        cb = codebase.make_codebase(rng, 3)
        f = codebase._pick_target(cb, rng, 3)
        new = codebase.refactor(rng, cb.funcs[f])
        a, b = cb.compile()[f], cb.compile({f: new})[f]
        assert all(a(x, y) == b(x, y) for x in range(10) for y in range(10)), "refactor changed behaviour"


def test_math_expression_answer_is_the_value() -> None:
    for seed in range(50):
        state, q = mathgen.task_expr(random.Random(seed), 3)
        expr = state.removeprefix("Compute ").removesuffix(".")
        assert isinstance(q.criteria, dict)
        assert q.criteria[str(q.answer)] == str(eval(expr, {"__builtins__": {}}))


def test_math_linear_answer_solves_the_equation() -> None:
    for seed in range(60):
        state, q = mathgen.task_linear(random.Random(seed), 3)
        if q.answer == CANNOT_TELL:
            assert "y" in state
            continue
        assert isinstance(q.criteria, dict)
        x = int(q.criteria[str(q.answer)])
        lhs, rhs = state.removeprefix("Solve for x: ").split(" = ")
        env = {"x": x}
        to_py = lambda s: re.sub(r"(\d)x", r"\1*x", s)  # noqa: E731
        assert eval(to_py(lhs), {"__builtins__": {}}, env) == eval(to_py(rhs), {"__builtins__": {}}, env)


def test_tabular_and_forecast_targets_are_exact_distributions() -> None:
    rng = random.Random(3)
    for d in range(1, 6):
        (ex,) = tabular.generate_table(rng, d)
        label = ex.questions[0]
        assert isinstance(label.target, dict)
        if len(ex.questions) == 2:
            assert math.isclose(float(ex.questions[1].target), list(label.target.values())[1], abs_tol=1e-6)  # ty: ignore[invalid-argument-type]
        for fex in tabular.generate_series(rng, d):
            _check_well_formed(fex)


def test_forecast_exceed_probability_matches_simulation() -> None:
    """The closed-form AR(1) h-step probability agrees with Monte Carlo on the same process."""
    phi, sigma, z0, h, c = 0.7, 2.0, 1.5, 3, 1.0
    mean = phi**h * z0
    sd = sigma * math.sqrt((1 - phi ** (2 * h)) / (1 - phi * phi))
    closed = 1 - tabular._phi((c - mean) / sd)
    rng = random.Random(0)
    hits = 0
    n = 40_000
    for _ in range(n):
        z = z0
        for _ in range(h):
            z = phi * z + rng.gauss(0, sigma)
        hits += z > c
    assert abs(hits / n - closed) < 0.01


def test_splits_are_disjoint_deterministic_and_respect_pinned_families() -> None:
    train = list(iter_examples(400, split="train", seed=1))
    test = list(iter_examples(150, split="test", seed=1))
    assert [e.id for e in train] == [e.id for e in iter_examples(400, split="train", seed=1)]
    assert not {e.group for e in train} & {e.group for e in test}
    assert len({e.id for e in train}) == len(train)
    assert any(e.family == "replay" for e in train)
    assert not any(e.family == "replay" for e in test)
    with pytest.raises(ValueError, match="held-out"):
        next(iter_examples(1, split="train", weights={"code": 1, "realcode": 1}))


def test_scorer_reference_points() -> None:
    exs = list(iter_examples(300, split="test", seed=2))
    oracle = score(exs, baseline_predictions(exs, "oracle"))
    uniform = score(exs, baseline_predictions(exs, "uniform"))
    assert oracle["family:code"]["accuracy"] == 1.0 and oracle["family:math"]["accuracy"] == 1.0
    assert oracle["all"]["brier"] < uniform["all"]["brier"]
    assert math.isclose(oracle["all"]["oracle_brier"], oracle["all"]["model_brier_on_oracle_items"], abs_tol=1e-6)


def test_realcode_held_out_examples() -> None:
    if not (realcode.cache_dir() / "psf__requests" / ".git").exists():
        pytest.skip("real repos not fetched (`loopwork data fetch-real`)")
    exs = list(iter_examples(60, split="test", seed=0, weights={"realcode": 1}))
    assert {e.task for e in exs} >= {"real.locate", "real.docstring", "real.calls", "real.masked"}
    for ex in exs:
        _check_well_formed(ex)
        assert ex.split == "test"


# ------------------------------------------------------------------ views, structure, haystack

SAMPLE = '''# Copyright 2024 Acme Corp. All rights reserved.
# Generated 2025-03-04T10:22:11 by build 9f3a2c7e1b
__version__ = "3.14.2"
BUILD_ID = "c0ffee1234abcd"

def charge(order, client, retries=3):
    """Charge the order."""
    timeout = settings["payment_timeout"]  # TODO(alice): configurable
    for attempt in range(retries):
        try:
            result = client.send(order)
            break
        except TimeoutError:
            logger.warning(f"attempt {attempt} for {order.id} timed out")
    else:
        raise PaymentDeclined("declined after retries, mail support@acme.io")
    emit("payment.charged", order)
    return result
'''


def test_volatile_drops_noise_and_keeps_structure() -> None:
    from loopwork.data.normalize import volatile

    out = volatile(SAMPLE)
    for gone in (
        "Copyright",
        "2025-03-04",
        "9f3a2c7e1b",
        "3.14.2",
        "c0ffee1234abcd",
        "TODO",
        "support@acme.io",
        "timed out",
    ):
        assert gone not in out
    for kept in (
        'settings["payment_timeout"]',
        'emit("payment.charged"',
        "raise PaymentDeclined(<str>)",
        "retries=3",
        '"""Charge the order."""',
    ):
        assert kept in out


def test_skeleton_keeps_control_flow_and_drops_logging() -> None:
    from loopwork.data.normalize import preview

    out = preview(SAMPLE)
    for kept in (
        "for attempt in range(retries):",
        "except TimeoutError:",
        "else:",
        "raise PaymentDeclined",
        'settings["payment_timeout"]',
    ):
        assert kept in out
    assert "logger.warning" not in out and "break" not in out


def test_anonymous_renames_consistently_and_keeps_attributes() -> None:
    from loopwork.data.normalize import anonymous

    out = anonymous(SAMPLE)
    assert "charge" not in out and "order" not in out.replace(".id", "")
    assert "def f1(v3, v4, v5=<num>):" in out  # __version__, BUILD_ID are v1, v2
    assert "v4.send(v3)" in out and ".warning(<str>)" in out  # attribute names are interfaces: kept


def test_preview_never_breaks_on_real_sources() -> None:
    from loopwork.data.normalize import preview
    from loopwork.data.selfsup import corpus

    for _path, lines in corpus()[:120]:
        src = "\n".join(lines)
        out = preview(src)
        assert out.strip() and len(out) <= len(src) + 200


def test_structure_labels_survive_the_text_the_model_sees() -> None:
    """Disguised copies keep the canonical form, edits change it, and both survive unparse/parse."""
    import ast

    from loopwork.data import structure

    same = edited = 0
    for _path, fns in structure.stdlib_functions()[:60]:
        for src in fns[:3]:
            fn = structure.parse_function(src)
            if fn is None:
                continue
            rng = random.Random(len(src))
            d = structure.disguise(fn, rng)
            assert structure.canonical(d) == structure.canonical(fn)
            reparsed = ast.parse(ast.unparse(d)).body[0]
            assert structure.canonical(reparsed) == structure.canonical(fn)
            same += 1
            m = structure.mutate(d, rng)
            if m is not None:
                edited += structure.canonical(ast.parse(ast.unparse(m)).body[0]) != structure.canonical(fn)
    assert same > 100 and edited > 0.8 * same


def test_struct_alpha_answer_is_the_anonymised_candidate() -> None:
    import textwrap

    from loopwork.data.normalize import anonymous

    for seed in range(40):
        for ex in FAMILIES["struct"](random.Random(seed), 3):
            if ex.task != "struct.alpha":
                continue
            q = ex.questions[0]
            snippet = ex.state.split("ANONYMISED CODE:\n", 1)[1].split("\n\nCANDIDATES:", 1)[0]
            blocks = dict(re.findall(r"--- (fn_\d) ---\n(.*?)(?=\n\n--- fn_|\Z)", ex.state, flags=re.S))
            assert anonymous(textwrap.dedent(blocks[str(q.answer)])).rstrip() == snippet


def test_haystack_needle_is_unique_and_visible_in_its_preview() -> None:
    from loopwork.data import haystack
    from loopwork.data.normalize import preview

    planted = 0
    for seed in range(60):
        rng = random.Random(seed)
        hay = haystack.make_hay(rng, 1 + seed % 5)
        res = haystack.plant(hay, rng, 1 + seed % 5)
        if res is None:
            continue
        tag, _query, needle = res
        assert hay.matching(tag) == [needle]
        text = preview(haystack.render_file(hay, needle.path, random.Random(0)))
        assert tag[1] in text  # the error / event / key / callee is on a structure line
        planted += 1
    assert planted > 40


def test_hay_examples_are_consistent() -> None:
    for seed in range(30):
        for ex in FAMILIES["hay"](random.Random(seed), 1 + seed % 5):
            _check_well_formed(ex)
            q = ex.questions[0]
            if ex.task == "hay.file":
                assert ex.meta["file"] == q.answer and f"=== {q.answer} ===" in ex.state
            if ex.task == "hay.present":
                assert (f"=== {ex.meta['file']} ===" in ex.state) == (q.answer == 1.0)


def test_real_find_only_the_answer_window_has_the_role_line() -> None:
    if not (realcode.cache_dir() / "psf__requests" / ".git").exists():
        pytest.skip("real repos not fetched (`loopwork data fetch-real`)")
    checked = 0
    for seed in range(80):
        rng = random.Random(seed)
        repo = realcode.load_repo(rng.choice(realcode.REPOS)[0])
        res = realcode.task_find(repo, rng, 1 + seed % 5)
        if res is None:
            continue
        state, q, _ = res
        name = re.findall(r"`(\w+)`", q.instructions)[-1]
        role = rf"\braise\b.*\b{name}\b" if "raises" in q.instructions else rf"\bexcept\b.*\b{name}\b"
        blocks = dict(re.findall(r"=== (\S+) \(preview lines [^)]*\) ===\n(.*?)(?=\n\n=== |\Z)", state, flags=re.S))
        assert re.search(role, blocks[str(q.answer)])
        assert not any(re.search(role, b) for p, b in blocks.items() if p != q.answer)
        checked += 1
    assert checked > 20


# ------------------------------------------------------------------ calibrated rewards, logic, trees, hf


def test_rewards_are_proper() -> None:
    from loopwork.data.rewards import brier_reward, confidence_reward, expected_brier_reward, expected_log_reward

    target = {"a": 0.6, "b": 0.3, "c": 0.1}
    best = expected_brier_reward(target, target)
    rng = random.Random(0)
    for _ in range(200):
        w = [rng.random() for _ in target]
        other = {k: v / sum(w) for k, v in zip(target, w, strict=True)}
        assert expected_brier_reward(other, target) <= best + 1e-12
        assert expected_log_reward(other, target) <= expected_log_reward(target, target) + 1e-12
    assert brier_reward({"a": 1.0, "b": 0.0}, "a") == 1.0
    # stated confidence: expected reward peaks at the true chance of being right
    p = 0.7
    grid = [i / 100 for i in range(101)]
    exp = [p * confidence_reward(1, q) + (1 - p) * confidence_reward(0, q) for q in grid]
    assert grid[exp.index(max(exp))] == p


def _dpll(clauses: list[tuple[int, ...]], fixed: dict[int, bool]) -> bool:
    """Independent satisfiability check (plain recursive search, no numpy)."""
    open_clauses = []
    for c in clauses:
        if any((x > 0) == fixed.get(abs(x)) for x in c if abs(x) in fixed):
            continue
        rest = tuple(x for x in c if abs(x) not in fixed)
        if not rest:
            return False
        open_clauses.append(rest)
    if not open_clauses:
        return True
    v = abs(open_clauses[0][0])
    return _dpll(open_clauses, {**fixed, v: True}) or _dpll(open_clauses, {**fixed, v: False})


def test_logic_labels_match_an_independent_solver() -> None:
    from loopwork.data import logic

    checked = 0
    for seed in range(120):
        for ex in logic.gen_cnf(random.Random(seed), 1 + seed % 5):
            clauses = [
                tuple(-int(t[5:]) if t.startswith("not ") else int(t[1:]) for t in line.split(". ", 1)[1].split(" or "))
                for line in ex.state.splitlines()
                if re.match(r"\d+\. ", line)
            ]
            q = ex.questions[0]
            if ex.task == "logic.sat":
                assert float(_dpll(clauses, {})) == q.answer
            elif ex.task == "logic.entail":
                lits = re.search(r"`(.+)`", q.instructions)[1].split(" or ")  # ty: ignore[not-subscriptable]
                neg = [(int(t[5:]),) if t.startswith("not ") else (-int(t[1:]),) for t in lits]
                assert float(not _dpll(clauses + neg, {})) == q.answer  # entailed iff F and not C is UNSAT
            checked += 1
    assert checked > 60


def test_rules_probability_matches_monte_carlo() -> None:
    from loopwork.data import logic

    ex = logic.gen_rules(random.Random(1), 4)[0]
    facts = re.findall(r"With probability ([\d.]+), (.+)\.", ex.state)
    rules = [(tuple(b.split(" and ")), h) for b, h in re.findall(r"If (.+), then (.+)\.", ex.state)]
    query = re.search(r"Is it true that (.+)\?", ex.questions[0].instructions)[1]  # ty: ignore[not-subscriptable]
    rng = random.Random(0)
    hits, n = 0, 30_000
    for _ in range(n):
        known = {f for p, f in facts if rng.random() < float(p)}
        changed = True
        while changed:
            changed = False
            for body, h in rules:
                if h not in known and all(b in known for b in body):
                    known.add(h)
                    changed = True
        hits += query in known
    assert abs(hits / n - float(ex.questions[0].target)) < 0.015  # ty: ignore[invalid-argument-type]


def test_diagnosis_posterior_recomputed_from_the_text() -> None:
    """The rendered evidence alone determines the target posterior."""
    from loopwork.data import ptree

    for seed in range(20):
        for ex in ptree.gen_diagnose(random.Random(seed), 1 + seed % 5):
            prior_txt = re.search(r"Prior: (.+)\.\n", ex.state)[1]  # ty: ignore[not-subscriptable]
            states = [s.rsplit(" ", 1) for s in prior_txt.split(", ")]
            names = [s for s, _ in states]
            post = [float(p) for _, p in states]
            like = {
                t: [float(x.rsplit(" ", 1)[1]) for x in row.split(", ")]
                for t, row in re.findall(r"^- (.+?): (.+)$", ex.state, flags=re.M)
            }
            for t, reading in re.findall(r"^\d+\. (.+?): (POSITIVE|negative)$", ex.state, flags=re.M):
                post = [p * (like[t][i] if reading == "POSITIVE" else 1 - like[t][i]) for i, p in enumerate(post)]
            z = sum(post)
            target = ex.questions[0].target
            assert isinstance(target, dict)
            for name, p in zip(names, post, strict=True):
                assert abs(target[name.replace(" ", "_")] - p / z) < 0.01  # prior shown rounded to 3 dp


def test_decision_tree_backward_induction() -> None:
    from loopwork.data.ptree import Node, _dist, _value

    leaf = lambda v: Node("leaf", payoff=v)  # noqa: E731
    gamble = Node("chance", children=[("win", 0.5, leaf(100.0)), ("lose", 0.5, leaf(0.0))])
    root = Node("decision", label="D1", children=[("safe", 1.0, leaf(40.0)), ("gamble", 1.0, gamble)])
    assert _value(root) == 50.0
    assert _dist(root) == {100.0: 0.5, 0.0: 0.5}


def test_hf_records_keep_official_splits() -> None:
    from loopwork.data import hf

    if not (hf.hf_dir() / "gsm8k.jsonl").exists():
        pytest.skip("HF samples not fetched (`loopwork data fetch-hf`)")
    train = list(iter_examples(150, split="train", seed=0, weights={"hf": 1}))
    test = list(iter_examples(150, split="test", seed=0, weights={"hf": 1}))
    for ex in train + test:
        _check_well_formed(ex)
    assert not any("arc" in ex.task for ex in train), "ARC is held out"
    assert all(ex.meta.get("source", ":train").split(":")[-1] == "train" for ex in train if ex.task != "hf.tabular")
    train_tabs = {ex.meta["dataset"].split("_", 2)[-1] for ex in train if ex.task == "hf.tabular"}
    test_tabs = {ex.meta["dataset"].split("_", 2)[-1] for ex in test if ex.task == "hf.tabular"}
    assert not train_tabs & test_tabs
