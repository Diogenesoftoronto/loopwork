"""Logic and proof decisions, made probabilistic with exact model counting.

A solver gives exact answers: every formula here is small enough to enumerate all assignments
(vectorised with numpy), so satisfiability, entailment, marginals and weighted model counts are
computed exactly, not estimated. Probabilistic questions carry the exact probability as `target`.

- `logic.sat`       noul  Is this CNF formula satisfiable? (random 3-SAT around the phase transition,
                          where about half are satisfiable and the question is hardest)
- `logic.entail`    noul  Does the formula entail this clause (does every model satisfy it)? A proof
                          question: yes iff formula AND NOT clause is unsatisfiable.
- `logic.marginal`  noul  Of all satisfying assignments, picked uniformly, is x_i true? target =
                          exact fraction of models with x_i true.
- `logic.wmc`       noul  Each variable is true independently with a stated probability: will the
                          random assignment satisfy the formula? target = exact weighted model count.
- `logic.rules`     noul  Probabilistic rules (ProbLog style): independent facts with probabilities,
                          definite if-then rules; is the query derivable? target = exact probability
                          over all fact worlds. Rule-chain depth grows with difficulty (proof depth).

`answer` is a realised outcome sampled from `target`, so hard labels are calibrated in expectation.
"""

from __future__ import annotations

import itertools
import random

import numpy as np

from loopwork.data.schema import DecisionExample, Question, stable_id

Clause = tuple[int, ...]  # literals: +i means x_i, -i means not x_i (1-based)


def _assignments(n: int) -> np.ndarray:
    idx = np.arange(2**n, dtype=np.uint32)[:, None]
    return ((idx >> np.arange(n, dtype=np.uint32)) & 1).astype(bool)


def satisfied(clauses: list[Clause], a: np.ndarray) -> np.ndarray:
    ok = np.ones(a.shape[0], dtype=bool)
    for c in clauses:
        lit = np.zeros(a.shape[0], dtype=bool)
        for x in c:
            lit |= a[:, x - 1] if x > 0 else ~a[:, -x - 1]
        ok &= lit
    return ok


def random_cnf(rng: random.Random, n: int, m: int, k: int = 3) -> list[Clause]:
    return [tuple(v if rng.random() < 0.5 else -v for v in rng.sample(range(1, n + 1), k)) for _ in range(m)]


def _lit(x: int) -> str:
    return f"x{x}" if x > 0 else f"not x{-x}"


def render_cnf(clauses: list[Clause]) -> str:
    return "\n".join(f"{i + 1}. {' or '.join(_lit(x) for x in c)}" for i, c in enumerate(clauses))


def _sample(rng: random.Random, p: float) -> float:
    return float(rng.random() < p)


def gen_cnf(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    n = (5, 7, 9, 12, 15)[difficulty - 1]
    task = rng.choice(["logic.sat", "logic.entail", "logic.marginal", "logic.wmc"])
    # small random 3-SAT has its 50% point above the asymptotic 4.27 clauses/variable
    centre = {5: 6.1, 7: 5.5, 9: 5.0, 12: 5.0, 15: 4.9}[n]  # measured ~50% satisfiable at each size
    ratio = rng.uniform(1.5, 3.0) if task == "logic.wmc" else rng.uniform(centre - 1.2, centre + 1.2)
    if task in ("logic.entail", "logic.marginal"):
        ratio = rng.uniform(2.0, 4.2)  # these need a satisfiable formula
    clauses = random_cnf(rng, n, max(2, round(ratio * n)))
    a = _assignments(n)
    ok = satisfied(clauses, a)
    models = a[ok]
    head = f"CNF FORMULA over x1..x{n}: every numbered clause must be true.\n{render_cnf(clauses)}"
    meta = {"n": n, "m": len(clauses), "models": int(ok.sum())}

    if task == "logic.sat":
        sat = float(ok.any())
        q = Question(
            "sat",
            "noul",
            "Is there an assignment of true/false to the variables that makes every clause true?",
            sat,
            target=sat,
        )
    elif task == "logic.entail":
        if not len(models):
            return []
        # half the time pick a clause every model satisfies (entailed), else a random 2-clause
        entailed = [
            (x, y)
            for x, y in itertools.combinations([v for i in range(1, n + 1) for v in (i, -i)], 2)
            if abs(x) != abs(y) and satisfied([(x, y)], models).all()
        ]
        c = (
            rng.choice(entailed)
            if entailed and rng.random() < 0.5
            else tuple(v if rng.random() < 0.5 else -v for v in rng.sample(range(1, n + 1), 2))
        )
        yes = float(satisfied([c], models).all())
        q = Question(
            "entails",
            "noul",
            f"Does the formula imply `{' or '.join(_lit(x) for x in c)}` (is it true in every satisfying assignment)?",
            yes,
            target=yes,
        )
    elif task == "logic.marginal":
        if not len(models):
            return []
        i = rng.randint(1, n)
        frac = float(models[:, i - 1].mean())
        q = Question(
            "marginal",
            "noul",
            f"One satisfying assignment is picked uniformly at random from all of them. Is x{i} true in it?",
            _sample(rng, frac),
            target=round(frac, 6),
        )
        meta["frac"] = frac
    else:
        probs = [rng.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) for _ in range(n)]
        pv = np.array(probs)
        w = np.where(a, pv, 1 - pv).prod(axis=1)
        p_sat = float(w[ok].sum())
        head += "\nEach variable is set true independently, with probability: " + ", ".join(
            f"x{i + 1}={p}" for i, p in enumerate(probs)
        )
        q = Question(
            "satisfied",
            "noul",
            "Will the random assignment make every clause true?",
            _sample(rng, p_sat),
            target=round(p_sat, 6),
        )
    group = stable_id("cnf", head)
    return [DecisionExample(stable_id(group, task), "logic", task, head, (q,), difficulty, group, meta)]


SUBJECTS = (
    "pump",
    "valve",
    "sensor",
    "fan",
    "relay",
    "battery",
    "router",
    "server",
    "alarm",
    "door",
    "boiler",
    "drone",
)
STATES = (
    "running",
    "open",
    "hot",
    "faulty",
    "charged",
    "online",
    "armed",
    "locked",
    "overloaded",
    "idle",
    "wet",
    "tripped",
)


def gen_rules(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    """Independent probabilistic facts + definite rules; exact P(query derivable)."""
    atoms = list(
        dict.fromkeys(
            f"the {s} is {t}" for s, t in zip(rng.sample(SUBJECTS, 12), rng.choices(STATES, k=12), strict=True)
        )
    )
    n_facts = min(len(atoms) - 3, 3 + difficulty)
    facts = atoms[:n_facts]
    derived = atoms[n_facts:]
    probs = {f: rng.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) for f in facts}
    depth = 1 + difficulty // 2
    rules: list[tuple[tuple[str, ...], str]] = []
    available = list(facts)
    for level in range(depth):
        heads = derived[level::depth] or [rng.choice(derived)]
        for h in heads:
            for _ in range(rng.randint(1, 2)):  # one or two alternative ways to derive h
                body = tuple(rng.sample(available, rng.randint(1, min(2, len(available)))))
                rules.append((body, h))
        available += heads
    query = rng.choice([h for _, h in rules[-max(1, len(rules) // 2) :]])

    def derivable(world: set[str]) -> bool:
        known = set(world)
        changed = True
        while changed:
            changed = False
            for body, h in rules:
                if h not in known and all(b in known for b in body):
                    known.add(h)
                    changed = True
        return query in known

    p_query = 0.0
    for bits in itertools.product([False, True], repeat=len(facts)):
        world = {f for f, b in zip(facts, bits, strict=True) if b}
        weight = 1.0
        for f, b in zip(facts, bits, strict=True):
            weight *= probs[f] if b else 1 - probs[f]
        if derivable(world):
            p_query += weight
    lines = [f"- With probability {probs[f]}, {f}." for f in facts]
    rule_lines = [f"- If {' and '.join(body)}, then {h}." for body, h in rules]
    rng.shuffle(rule_lines)
    state = (
        "FACTS (each true independently with the given probability):\n"
        + "\n".join(lines)
        + "\nRULES (nothing else makes a statement true):\n"
        + "\n".join(rule_lines)
    )
    q = Question("query", "noul", f"Is it true that {query}?", _sample(rng, p_query), target=round(p_query, 6))
    group = stable_id("rules", state, query)
    return [
        DecisionExample(stable_id(group, "r"), "logic", "logic.rules", state, (q,), difficulty, group, {"depth": depth})
    ]


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    return gen_rules(rng, difficulty) if rng.random() < 0.3 else gen_cnf(rng, difficulty)
