"""Synthetic Python codebases with answers known for sure (jevgrep- and jev-code-style decisions).

Each codebase is a small package: a `config.py` of integer constants and several modules of
two-argument integer functions that call each other along a random DAG. Every answer is computed by
executing the generated code (or a mutated copy of it), never by a model:

- `code.eval`    choice  What does `f(a, b)` return? (distractors come from mutated copies of `f`)
- `code.test`    noul    Does `assert f(a, b) == v` pass?
- `code.calls`   noul    Does calling `f` ever run `g`, directly or through other functions?
- `code.locate`  choice  Which file defines the function that calls `g` and reads `C`? (jevgrep)
- `code.masked`  choice  Which line fills `<MASK>` so the shown asserts pass? (exactly one does)
- `code.change`  choice  Does this diff change behaviour on inputs 0..9, or is it a refactor?

Masking what doesn't matter: functions outside the dependency closure of the queried function cannot
affect the answer, so their bodies are elided to `...` with probability that falls as difficulty
rises (all masked at difficulty 1, none at 5). Easy items are short and focused; hard items carry the
full codebase as noise.

Abstention: `code.eval` sometimes withholds a file that the queried function depends on; the right
answer is then `cannot_tell`. The `cannot_tell` option also appears on answerable items, so its
presence is not a cue.
"""

from __future__ import annotations

import difflib
import random
from collections.abc import Callable, Iterable, Set
from dataclasses import dataclass, replace
from typing import Any

from loopwork.data.schema import CANNOT_TELL, DecisionExample, Question, options_with_cannot_tell, stable_id

DOMAINS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "billing": (("invoice", "tax", "discount", "fee", "credit", "refund", "balance", "ledger"), ("RATE", "CAP")),
    "logistics": (("parcel", "route", "depot", "weight", "fuel", "pallet", "dock", "manifest"), ("LIMIT", "SPAN")),
    "telemetry": (("event", "sample", "buffer", "metric", "span", "batch", "probe", "window"), ("FLUSH", "SLOTS")),
    "scheduling": (("shift", "slot", "crew", "task", "queue", "lane", "quota", "roster"), ("SHIFTS", "GRACE")),
    "inventory": (("stock", "order", "bin", "lot", "supplier", "unit", "reserve", "sku"), ("MIN", "BATCH")),
    "auth": (("token", "session", "role", "grant", "nonce", "scope", "claim", "audit"), ("TTL", "RETRIES")),
}
VERBS = ("compute", "adjust", "scale", "merge", "score", "apply", "settle", "derive", "rank", "clamp", "count", "pack")
MOD = 100
GRID = range(10)


@dataclass(slots=True, frozen=True)
class Stmt:
    op: str  # "=" (first statement only), "+", "-", "*"
    kind: str  # "param" | "lit" | "const" | "call"
    val: str | int
    args: tuple[str, str] = ("x", "y")  # call arguments; may mention "t"

    def render(self, var: str = "t") -> str:
        if self.kind == "call":
            a0, a1 = (var if a == "t" else a for a in self.args)
            operand = f"{self.val}({a0}, {a1})"
        else:
            operand = var if self.val == "t" else str(self.val)
        return f"{var} = {operand}" if self.op == "=" else f"{var} = {var} {self.op} {operand}"

    def uses_t(self) -> bool:
        return self.kind == "call" and "t" in self.args


@dataclass(slots=True, frozen=True)
class Func:
    name: str
    module: str
    body: tuple[Stmt, ...]
    var: str = "t"

    @property
    def calls(self) -> set[str]:
        return {str(s.val) for s in self.body if s.kind == "call"}

    @property
    def consts(self) -> set[str]:
        return {str(s.val) for s in self.body if s.kind == "const"}

    def source(self, *, masked: bool = False) -> str:
        noun = self.name.split("_", 1)[1]
        head = f'def {self.name}(x, y):\n    """{self.name.split("_")[0].capitalize()} the {noun}."""\n'
        if masked:
            return head + "    ...\n"
        lines = [f"    {s.render(self.var)}" for s in self.body]
        return head + "\n".join(lines) + f"\n    return {self.var} % {MOD}\n"


@dataclass(slots=True)
class Codebase:
    pkg: str
    consts: dict[str, int]
    funcs: dict[str, Func]  # in definition (topological) order: a function only calls earlier ones
    modules: list[str]

    def path(self, module: str) -> str:
        return f"{self.pkg}/{module}.py"

    def closure(self, name: str) -> set[str]:
        """`name` plus every function it can reach through calls."""
        seen, todo = set(), [name]
        while todo:
            f = todo.pop()
            if f not in seen:
                seen.add(f)
                todo.extend(self.funcs[f].calls)
        return seen

    def depth(self, name: str) -> int:
        calls = self.funcs[name].calls
        return 0 if not calls else 1 + max(self.depth(c) for c in calls)

    def module_source(self, module: str, *, masked: Set[str] = frozenset()) -> str:
        if module == "config":
            return "\n".join(f"{k} = {v}" for k, v in self.consts.items()) + "\n"
        fs = [f for f in self.funcs.values() if f.module == module]
        imports: dict[str, set[str]] = {}
        for f in fs:
            for c in f.calls:
                if self.funcs[c].module != module:
                    imports.setdefault(self.funcs[c].module, set()).add(c)
            if f.consts:
                imports.setdefault("config", set()).update(f.consts)
        head = "".join(f"from .{m} import {', '.join(sorted(n))}\n" for m, n in sorted(imports.items()))
        body = "\n\n".join(f.source(masked=f.name in masked) for f in fs)
        return (head + "\n\n" if head else "") + body

    def render(self, *, masked: Set[str] = frozenset(), hidden: Set[str] = frozenset()) -> str:
        files = ["config", *self.modules]
        tree = "\n".join(f"  {self.path(m)}" for m in files)
        parts = [f"REPOSITORY {self.pkg}/\n{tree}"]
        for m in files:
            if m in hidden:
                parts.append(f"=== {self.path(m)} === (contents not shown)")
            else:
                parts.append(f"=== {self.path(m)} ===\n{self.module_source(m, masked=masked).rstrip()}")
        return "\n\n".join(parts)

    def compile(self, overrides: dict[str, Func] | None = None) -> dict[str, Callable[[int, int], int]]:
        """Execute the (flattened) package; `overrides` swaps in mutated functions."""
        funcs = {**self.funcs, **(overrides or {})}
        src = "\n".join(f"{k} = {v}" for k, v in self.consts.items())
        src += "\n\n" + "\n\n".join(f.source() for f in funcs.values())
        ns: dict[str, Any] = {"__builtins__": {}}
        exec(compile(src, f"<{self.pkg}>", "exec"), ns)
        return {name: ns[name] for name in funcs}


# --------------------------------------------------------------------------- generation


def make_codebase(rng: random.Random, difficulty: int) -> Codebase:
    domain = rng.choice(sorted(DOMAINS))
    nouns, const_stems = DOMAINS[domain]
    n_modules = min(len(nouns), 1 + difficulty + rng.randint(0, 1))
    modules = rng.sample(nouns, n_modules)
    consts = {f"{stem}_{i}" if i else stem: rng.randint(2, 9) for stem in const_stems for i in range(2)}
    pkg = f"{domain}_{rng.randint(10, 99)}"
    funcs: dict[str, Func] = {}
    order = [m for m in modules for _ in range(rng.randint(2, 3))]
    rng.shuffle(order)
    p_call = 0.25 + 0.1 * difficulty
    for module in order:
        name = f"{rng.choice(VERBS)}_{module}"
        while name in funcs:
            name = f"{rng.choice(VERBS)}_{module}_{len(funcs)}"
        body = [Stmt("=", "param", rng.choice("xy"))]
        body += [_random_stmt(rng, consts, list(funcs), p_call) for _ in range(rng.randint(1, 1 + difficulty))]
        funcs[name] = Func(name, module, tuple(body))
    return Codebase(pkg, consts, funcs, sorted(modules))


def _random_stmt(rng: random.Random, consts: dict[str, int], callable_: list[str], p_call: float) -> Stmt:
    if callable_ and rng.random() < p_call:
        args = rng.choice([("t", "x"), ("y", "t"), ("x", "y"), ("t", "y")])
        return Stmt(rng.choice("+-"), "call", rng.choice(callable_), args)
    if rng.random() < 0.25:
        return Stmt("*", "lit", rng.randint(2, 4))
    kind = rng.choice(["param", "lit", "const"])
    val: str | int = (
        rng.choice("xy") if kind == "param" else rng.randint(1, 9) if kind == "lit" else rng.choice(sorted(consts))
    )
    return Stmt(rng.choice("+-"), kind, val)


def mutate(rng: random.Random, f: Func, consts: dict[str, int]) -> Func:
    """One small behaviour edit of a non-first statement (may, rarely, be behaviour-preserving)."""
    i = rng.randrange(1, len(f.body)) if len(f.body) > 1 else 0
    s = f.body[i]
    choices: list[Stmt] = []
    if s.op in "+-":
        choices.append(replace(s, op="-" if s.op == "+" else "+"))
    if s.kind == "lit":
        choices.append(replace(s, val=int(s.val) + rng.choice([-1, 1]) or 2))
    if s.kind == "param" or s.op == "=":
        choices.append(replace(s, val="y" if s.val == "x" else "x"))
    if s.kind == "const":
        choices.append(replace(s, val=rng.choice([c for c in consts if c != s.val])))
    if s.kind == "call":
        choices.append(replace(s, args=(s.args[1], s.args[0])))
    body = list(f.body)
    body[i] = rng.choice(choices) if choices else replace(s, op="+") if s.op == "-" else replace(s, op="-")
    return replace(f, body=tuple(body))


def refactor(rng: random.Random, f: Func) -> Func:
    """A behaviour-preserving rewrite (renamed accumulator, t*2 -> t+t, swapped independent adds)."""
    options: list[Func] = [replace(f, var=rng.choice(["acc", "total", "value"]))]
    body = list(f.body)
    for i, s in enumerate(body):
        if s.op == "*" and s.val == 2:
            options.append(replace(f, body=(*body[:i], Stmt("+", "param", "t"), *body[i + 1 :])))
    for i in range(1, len(body) - 1):
        a, b = body[i], body[i + 1]
        if a.op in "+-" and b.op in "+-" and not a.uses_t() and not b.uses_t():
            options.append(replace(f, body=(*body[:i], b, a, *body[i + 2 :])))
    return rng.choice(options)


# --------------------------------------------------------------------------- tasks


def _mask_set(cb: Codebase, relevant: set[str], rng: random.Random, difficulty: int) -> set[str]:
    p = max(0.0, 1.0 - 0.25 * (difficulty - 1))
    return {n for n in cb.funcs if n not in relevant and rng.random() < p}


def _pick_target(cb: Codebase, rng: random.Random, difficulty: int) -> str:
    want = min(difficulty, max(cb.depth(n) for n in cb.funcs))
    pool = [n for n in cb.funcs if cb.depth(n) >= want]
    return rng.choice(pool)


def _value_options(rng: random.Random, truth: int, wrong: Iterable[int]) -> tuple[dict[str, str], str]:
    vals = [v for v in dict.fromkeys(wrong) if v != truth][:3]
    while len(vals) < 3:
        v = (truth + rng.choice([-2, -1, 1, 2, 10, -10])) % MOD
        if v != truth and v not in vals:
            vals.append(v)
    allv = [truth, *vals]
    rng.shuffle(allv)
    opts = {f"returns_{v}": f"It returns {v}." for v in allv}
    return opts, f"returns_{truth}"


def task_eval(cb: Codebase, rng: random.Random, difficulty: int) -> tuple[str, list[Question], dict[str, Any]] | None:
    f = _pick_target(cb, rng, difficulty)
    a, b = rng.choice(GRID), rng.choice(GRID)
    truth = cb.compile()[f](a, b)
    wrong = [cb.compile({f: mutate(rng, cb.funcs[f], cb.consts)})[f](a, b) for _ in range(6)]
    opts, answer = _value_options(rng, truth, wrong)
    closure = cb.closure(f)
    hide: set[str] = set()
    deps = sorted(
        {cb.funcs[n].module for n in closure} | ({"config"} if any(cb.funcs[n].consts for n in closure) else set())
    )
    if rng.random() < 0.15:
        hide = {rng.choice(deps)}
        answer = CANNOT_TELL
    opts = options_with_cannot_tell(opts, include=bool(hide) or rng.random() < 0.5)
    state = cb.render(masked=_mask_set(cb, closure, rng, difficulty), hidden=hide)
    q = Question("value", "choice", f"What does `{f}({a}, {b})` return?", answer, opts)
    return state, [q], {"function": f, "hidden": sorted(hide)}


def task_test(cb: Codebase, rng: random.Random, difficulty: int) -> tuple[str, list[Question], dict[str, Any]] | None:
    f = _pick_target(cb, rng, difficulty)
    a, b = rng.choice(GRID), rng.choice(GRID)
    truth = cb.compile()[f](a, b)
    passes = rng.random() < 0.5
    v = truth if passes else cb.compile({f: mutate(rng, cb.funcs[f], cb.consts)})[f](a, b)
    if v == truth and not passes:
        v = (truth + rng.choice([1, -1, 10])) % MOD
    state = cb.render(masked=_mask_set(cb, cb.closure(f), rng, difficulty))
    state += f"\n\n=== tests/test_{f}.py ===\ndef test_{f}():\n    assert {f}({a}, {b}) == {v}"
    q = Question(
        "passes", "noul", f"Does `test_{f}` pass?", 1.0 if v == truth else 0.0, target=1.0 if v == truth else 0.0
    )
    return state, [q], {"function": f}


def task_calls(cb: Codebase, rng: random.Random, difficulty: int) -> tuple[str, list[Question], dict[str, Any]] | None:
    f = _pick_target(cb, rng, difficulty)
    reach = cb.closure(f) - {f}
    others = [n for n in cb.funcs if n not in reach and n != f]
    yes = bool(reach) and (not others or rng.random() < 0.5)
    if yes:
        hops = {n: _hops(cb, f, n) for n in reach}
        g = max(reach, key=lambda n: (hops[n], rng.random())) if rng.random() < 0.5 else rng.choice(sorted(reach))
    elif others:
        g = rng.choice(others)
    else:
        return None
    state = cb.render(masked=_mask_set(cb, cb.closure(f) | {g}, rng, difficulty))
    instr = f"Does calling `{f}` ever execute `{g}`, either directly or through other functions?"
    return state, [Question("reaches", "noul", instr, float(yes), target=float(yes))], {"function": f, "other": g}


def _hops(cb: Codebase, src: str, dst: str) -> int:
    frontier, seen, d = {src}, {src}, 0
    while frontier and dst not in frontier:
        frontier = {c for n in frontier for c in cb.funcs[n].calls} - seen
        seen |= frontier
        d += 1
    return d


def task_locate(cb: Codebase, rng: random.Random, difficulty: int) -> tuple[str, list[Question], dict[str, Any]] | None:
    feats = {n: {("calls", c) for c in f.calls} | {("reads", c) for c in f.consts} for n, f in cb.funcs.items()}
    names = list(cb.funcs)
    rng.shuffle(names)
    for n in names:
        mine = sorted(feats[n])
        rng.shuffle(mine)
        for size in (1, 2):
            for i in range(len(mine) - size + 1):
                desc = set(mine[i : i + size])
                if sum(desc <= feats[m] for m in cb.funcs) == 1:
                    words = [f"calls `{v}`" if k == "calls" else f"uses the constant `{v}`" for k, v in sorted(desc)]
                    opts = {cb.path(m): f"Defined in {cb.path(m)}" for m in cb.modules}
                    instr = f"Which file defines the function that {' and '.join(words)}?"
                    q = Question("file", "choice", instr, cb.path(cb.funcs[n].module), opts)
                    return cb.render(), [q], {"function": n}
    return None


def task_masked(cb: Codebase, rng: random.Random, difficulty: int) -> tuple[str, list[Question], dict[str, Any]] | None:
    f = _pick_target(cb, rng, difficulty)
    fn = cb.funcs[f]
    if len(fn.body) < 2:
        return None
    run = cb.compile()[f]
    probes = [(a, b) for a, b in ((rng.choice(GRID), rng.choice(GRID)) for _ in range(3))]
    asserts = [(a, b, run(a, b)) for a, b in probes]
    i = rng.randrange(1, len(fn.body))
    truth = fn.body[i].render(fn.var)
    wrong: list[str] = []
    for _ in range(20):
        body = list(fn.body)
        body[i] = mutate(rng, replace(fn, body=(fn.body[0], fn.body[i])), cb.consts).body[1]
        line = body[i].render(fn.var)
        if line == truth or line in wrong:
            continue
        g = cb.compile({f: replace(fn, body=tuple(body))})[f]
        if any(g(a, b) != v for a, b, v in asserts):
            wrong.append(line)
        if len(wrong) == 3:
            break
    if len(wrong) < 2:
        return None
    lines = [truth, *wrong]
    rng.shuffle(lines)
    keys = [f"line_{j}" for j in range(len(lines))]
    opts = dict(zip(keys, (f"`{ln}`" for ln in lines), strict=True))
    masked_src = fn.source().replace(f"    {truth}\n", "    <MASK>\n", 1).rstrip()
    tests = "\n".join(f"assert {f}({a}, {b}) == {v}" for a, b, v in asserts)
    others = _mask_set(cb, cb.closure(f), rng, difficulty)
    state = cb.render(masked=others | {f}).replace(fn.source(masked=True).rstrip(), masked_src, 1)
    state += f"\n\n=== tests/test_{f}.py ===\n{tests}"
    q = Question(
        "line",
        "choice",
        f"Which line replaces `<MASK>` in `{f}` so that every assert passes?",
        keys[lines.index(truth)],
        opts,
    )
    return state, [q], {"function": f}


def task_change(cb: Codebase, rng: random.Random, difficulty: int) -> tuple[str, list[Question], dict[str, Any]] | None:
    f = _pick_target(cb, rng, difficulty)
    old = cb.funcs[f]
    new = refactor(rng, old) if rng.random() < 0.5 else mutate(rng, old, cb.consts)
    a_run, b_run = cb.compile()[f], cb.compile({f: new})[f]
    same = all(a_run(x, y) == b_run(x, y) for x in GRID for y in GRID)
    diff = "\n".join(_unified(old.source().splitlines(), new.source().splitlines()))
    state = cb.render(masked=_mask_set(cb, cb.closure(f), rng, difficulty))
    state += f"\n\n=== proposed change to {cb.path(old.module)} ===\n{diff}"
    opts = {
        "refactor": "No behaviour change: same result for every input in range.",
        "behaviour_change": "Behaviour change: some input in range gives a different result.",
    }
    instr = f"Considering all integer inputs x and y from 0 to 9, does this change alter what `{f}` returns?"
    return (
        state,
        [Question("change", "choice", instr, "refactor" if same else "behaviour_change", opts)],
        {"function": f},
    )


def _unified(a: list[str], b: list[str]) -> list[str]:
    return [ln for ln in difflib.unified_diff(a, b, lineterm="", n=10)][2:]


TASKS: dict[str, Callable[[Codebase, random.Random, int], tuple[str, list[Question], dict[str, Any]] | None]] = {
    "code.eval": task_eval,
    "code.test": task_test,
    "code.calls": task_calls,
    "code.locate": task_locate,
    "code.masked": task_masked,
    "code.change": task_change,
}


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    """One synthetic codebase, one example per task (all share the codebase's group)."""
    cb = make_codebase(rng, difficulty)
    group = stable_id("code", cb.pkg, sorted(cb.funcs), rng.random())
    out = []
    for task, fn in TASKS.items():
        res = fn(cb, rng, difficulty)
        if res is None:
            continue
        state, qs, meta = res
        out.append(DecisionExample(stable_id(group, task), "code", task, state, tuple(qs), difficulty, group, meta))
    return out
