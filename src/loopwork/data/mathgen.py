"""Math decisions with exact answers and wrong options built from common mistakes.

- `math.expr`     choice  Value of an integer expression; distractors: left-to-right evaluation
                          (ignoring precedence), one sign flipped, one term dropped.
- `math.linear`   choice  Solve a*x + b = c*x + d; distractors: sign error, forgot the x term on
                          the right, off by one. Sometimes underdetermined (two unknowns, one
                          equation): the answer is then `cannot_tell`.
- `math.modpow`   choice  a^b mod m; distractors: a*b mod m, a^(b-1) mod m, a^b mod (m-1).
- `math.steps`    choice  A worked evaluation, possibly with one wrong step: which step is first
                          wrong (or none)? Later steps follow from the wrong value, as real errors do.
- `math.word`     choice  Templated word problems (rates, totals, sharing).

Difficulty adds operations, larger numbers and more steps.
"""

from __future__ import annotations

import random

from loopwork.data.schema import CANNOT_TELL, DecisionExample, Question, options_with_cannot_tell, stable_id


def _choice_options(
    rng: random.Random, truth: int, wrong: list[int], *, cannot: bool, answer: str | None = None
) -> tuple[dict[str, str], str]:
    vals: list[int] = []
    for v in wrong:
        if v != truth and v not in vals:
            vals.append(v)
    vals = vals[:3]
    while len(vals) < 3:
        v = truth + rng.choice([-3, -2, -1, 1, 2, 3, 10, -10])
        if v != truth and v not in vals:
            vals.append(v)
    allv = [truth, *vals]
    rng.shuffle(allv)
    opts = options_with_cannot_tell({f"v{i}": str(v) for i, v in enumerate(allv)}, include=cannot)
    return opts, answer or f"v{allv.index(truth)}"


def _ltr(tokens: list[str]) -> int:
    acc = int(tokens[0])
    for i in range(1, len(tokens), 2):
        op, v = tokens[i], int(tokens[i + 1])
        acc = acc + v if op == "+" else acc - v if op == "-" else acc * v
    return acc


def _ev(tokens: list[str]) -> int:
    return int(eval(" ".join(tokens), {"__builtins__": {}}))


def _flat_expr(rng: random.Random, difficulty: int) -> list[str]:
    n_ops = 1 + difficulty
    hi = 9 if difficulty <= 2 else 20 if difficulty <= 4 else 50
    toks = [str(rng.randint(1, hi))]
    for _ in range(n_ops):
        op = rng.choice(["+", "-", "*", "*"] if difficulty >= 2 else ["+", "-", "*"])
        toks += [op, str(rng.randint(2, 9) if op == "*" else rng.randint(1, hi))]
    return toks


def task_expr(rng: random.Random, difficulty: int) -> tuple[str, Question]:
    toks = _flat_expr(rng, difficulty)
    truth = _ev(toks)
    wrong = [_ltr(toks)]
    for i in range(1, len(toks), 2):
        if toks[i] in "+-":
            flipped = [*toks[:i], "+" if toks[i] == "-" else "-", *toks[i + 1 :]]
            wrong.append(_ev(flipped))
    wrong.append(_ev(toks[:-2]))
    opts, ans = _choice_options(rng, truth, wrong, cannot=False)
    return f"Compute {' '.join(toks)}.", Question("value", "choice", "What is the value?", ans, opts)


def task_linear(rng: random.Random, difficulty: int) -> tuple[str, Question]:
    hi = 5 + 3 * difficulty
    if rng.random() < 0.12:
        a, b, c = rng.randint(2, hi), rng.randint(2, hi), rng.randint(1, 5 * hi)
        opts, _ = _choice_options(rng, c // a, [c // b, (c - b) // a], cannot=True)
        return f"Given {a}x + {b}y = {c}.", Question("x", "choice", "What is x?", CANNOT_TELL, opts)
    x = rng.randint(-hi, hi)
    a = rng.randint(2, hi)
    c = rng.choice([v for v in range(-hi, hi + 1) if v != a])
    b = rng.randint(-hi * 2, hi * 2)
    d = (a - c) * x + b
    wrong = [-x, x + 1, x - 1]
    if (d - b) % a == 0:
        wrong.insert(0, (d - b) // a)
    ds = f"+ {d}" if d >= 0 else f"- {-d}"
    bs = f"+ {b}" if b >= 0 else f"- {-b}"
    eq = f"{a}x {bs} = {c}x {ds}".replace("= 0x + ", "= ").replace("= 0x - ", "= -")
    opts, ans = _choice_options(rng, x, wrong, cannot=rng.random() < 0.5)
    return f"Solve for x: {eq}", Question("x", "choice", "What is x?", ans, opts)


def task_modpow(rng: random.Random, difficulty: int) -> tuple[str, Question]:
    a, b, m = rng.randint(2, 20 * difficulty), rng.randint(2, 3 + 2 * difficulty), rng.randint(5, 13 + 10 * difficulty)
    truth = pow(a, b, m)
    opts, ans = _choice_options(rng, truth, [(a * b) % m, pow(a, b - 1, m), pow(a, b, m - 1)], cannot=False)
    return f"Compute {a}^{b} mod {m}.", Question("value", "choice", "What is the value?", ans, opts)


def task_steps(rng: random.Random, difficulty: int) -> tuple[str, Question]:
    toks = _flat_expr(rng, difficulty)
    steps: list[str] = []
    cur = list(toks)
    bad_at = rng.randrange(len(toks) // 2) if rng.random() < 0.6 else None
    k = 0
    while len(cur) > 1:
        i = next((j for j in range(1, len(cur), 2) if cur[j] == "*"), 1)
        x, op, y = int(cur[i - 1]), cur[i], int(cur[i + 1])
        v = x * y if op == "*" else x + y if op == "+" else x - y
        if k == bad_at:
            v += rng.choice([-2, -1, 1, 2, 10])
        cur = [*cur[: i - 1], str(v), *cur[i + 2 :]]
        steps.append(f"Step {k + 1}: {x} {op} {y} = {v}, giving {' '.join(cur)}")
        k += 1
    keys = [f"step_{j + 1}" for j in range(len(steps))] + ["none"]
    texts = [f"Step {j + 1} is the first wrong step." for j in range(len(steps))] + ["Every step is correct."]
    state = f"Evaluate {' '.join(toks)} (multiplication before addition and subtraction).\n" + "\n".join(steps)
    ans = "none" if bad_at is None else f"step_{bad_at + 1}"
    q = Question(
        "first_error", "choice", "Which step is the first wrong one?", ans, dict(zip(keys, texts, strict=True))
    )
    return state, q


WORD = (
    (
        "A pump fills {a} litres per minute. A tank holds {b} litres and already has {c} litres. How many whole minutes until it is full or overflowing?",
        lambda a, b, c: -(-(b - c) // a),
    ),
    (
        "A shop sells pens at {a} cents each. Buying {b} pens with a {c}-cent coupon off the total costs how many cents?",
        lambda a, b, c: a * b - c,
    ),
    (
        "{b} sweets are shared equally among {a} children; the leftover {c} are kept back first. How many does each child get?",
        lambda a, b, c: (b - c) // a,
    ),
    (
        "A train travels {a} km per hour for {b} hours, then {c} km more. How many km in total?",
        lambda a, b, c: a * b + c,
    ),
)


def task_word(rng: random.Random, difficulty: int) -> tuple[str, Question]:
    tpl, fn = rng.choice(WORD)
    a = rng.randint(2, 4 + 3 * difficulty)
    c = rng.randint(1, 3 + 4 * difficulty)
    b = rng.randint(c + a, c + a * (5 + 5 * difficulty))
    truth = fn(a, b, c)
    opts, ans = _choice_options(
        rng, truth, [truth + 1, truth - 1, fn(a, b, 0), fn(a, c, b) if b != c else truth + 2], cannot=False
    )
    return tpl.format(a=a, b=b, c=c), Question("value", "choice", "What is the answer?", ans, opts)


TASKS = {
    "math.expr": task_expr,
    "math.linear": task_linear,
    "math.modpow": task_modpow,
    "math.steps": task_steps,
    "math.word": task_word,
}


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    task = rng.choice(sorted(TASKS))
    state, q = TASKS[task](rng, difficulty)
    group = stable_id("math", task, state)  # identical problems always land in the same split
    return [DecisionExample(stable_id(group, "m"), "math", task, state, (q,), difficulty, group)]
