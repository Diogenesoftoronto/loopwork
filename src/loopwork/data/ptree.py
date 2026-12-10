"""Probabilistic decision problems with exact answers, including ones whose state grows over time.

- `seq.diagnose`  choice  A system is in one of K hidden states (prior given). Tests are run one by
                          one; each test's chance of a positive reading under each hidden state is
                          given. After t observations: which state is it? target = exact Bayes
                          posterior. One scenario is asked at several t (same group, `meta["step"]`),
                          so calibration can be read off as a function of how much state has piled
                          up: `loopwork data score --by step`.
- `tree.best`     choice  A decision tree with chance nodes and payoffs: which first action has the
                          highest expected payoff, acting optimally afterwards (backward induction)?
                          Ties within 2% are skipped, so the answer is unique.
- `tree.reach`    noul    Following the optimal policy, will the payoff be at least X? target = exact
                          probability; deeper trees at higher difficulty.

`answer` is a realised outcome (the true hidden state, a sampled path), so hard labels are calibrated
in expectation; `target` is exact.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from loopwork.data.schema import DecisionExample, Question, stable_id

SYSTEMS = (
    ("pump", ("healthy", "worn bearing", "clogged intake", "seal leak")),
    ("patient", ("no infection", "viral infection", "bacterial infection", "allergy")),
    ("server", ("normal", "memory leak", "disk failing", "network fault")),
    ("battery", ("good", "aged", "damaged cell", "faulty charger")),
)
TESTS = ("vibration check", "temperature probe", "pressure test", "log scan", "blood panel", "load test",
         "voltage reading", "acoustic scan", "latency probe", "visual inspection", "spectrum test", "cycle test")  # fmt: skip


def gen_diagnose(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    system, all_states = rng.choice(SYSTEMS)
    k = 2 if difficulty == 1 else rng.choice([2, 3, 4]) if difficulty <= 3 else 4
    states = list(all_states[:k])
    prior = [rng.uniform(0.2, 1.0) for _ in states]
    prior = [p / sum(prior) for p in prior]
    T = (4, 8, 12, 20, 32)[difficulty - 1]
    n_kinds = min(len(TESTS), 3 + difficulty)
    kinds = rng.sample(TESTS, n_kinds)
    like = {t: [round(rng.uniform(0.05, 0.95), 2) for _ in states] for t in kinds}  # P(positive | state)
    truth = rng.choices(range(k), weights=prior)[0]
    seq = []
    for _ in range(T):
        t = rng.choice(kinds)
        seq.append((t, rng.random() < like[t][truth]))

    group = stable_id("diagnose", system, rng.random())
    steps = sorted({1, 2, 4, 8, 16, 32, T} & set(range(1, T + 1)))
    out = []
    post = list(prior)
    done = 0
    table = "\n".join(f"- {t}: " + ", ".join(f"{s} {like[t][i]}" for i, s in enumerate(states)) for t in kinds)
    head = (
        f"A {system} is in exactly one hidden state. Prior: "
        + ", ".join(f"{s} {round(p, 3)}" for s, p in zip(states, prior, strict=True))
        + f".\nChance each test reads POSITIVE, by hidden state (readings are independent given the state):\n{table}"
    )
    for step in steps:
        for t, pos in seq[done:step]:
            post = [p * (like[t][i] if pos else 1 - like[t][i]) for i, p in enumerate(post)]
            z = sum(post)
            post = [p / z for p in post]
        done = step
        obs = "\n".join(f"{i + 1}. {t}: {'POSITIVE' if pos else 'negative'}" for i, (t, pos) in enumerate(seq[:step]))
        state = f"{head}\nReadings so far ({step}):\n{obs}"
        keys = [s.replace(" ", "_") for s in states]
        q = Question(
            "state",
            "choice",
            f"Which hidden state is the {system} in?",
            keys[truth],
            {kk: s for kk, s in zip(keys, states, strict=True)},
            target={kk: round(p, 6) for kk, p in zip(keys, post, strict=True)},
        )
        out.append(
            DecisionExample(
                stable_id(group, step),
                "ptree",
                "seq.diagnose",
                state,
                (q,),
                difficulty,
                group,
                {"step": step, "states": k},
            )
        )
    return out


@dataclass
class Node:
    kind: str  # "decision" | "chance" | "leaf"
    label: str = ""
    payoff: float = 0.0
    children: list[tuple[str, float, Node]] = field(default_factory=list)  # (action/outcome, prob, child)


ACTIONS = ("launch", "wait", "test first", "hire contractor", "repair", "replace", "expand", "hedge", "sell", "pilot")
OUTCOMES = ("strong demand", "weak demand", "passes", "fails", "delay", "on time", "price rises", "price falls")


def _tree(rng: random.Random, depth: int, counter: list[int]) -> Node:
    counter[0] += 1
    if depth == 0:
        return Node("leaf", payoff=float(rng.randrange(-50, 201, 5)))
    node = Node("decision", label=f"D{counter[0]}")
    for act in rng.sample(ACTIONS, rng.randint(2, 3)):
        if rng.random() < 0.2:
            node.children.append((act, 1.0, Node("leaf", payoff=float(rng.randrange(-20, 121, 5)))))
            continue
        chance = Node("chance")
        outs = rng.sample(OUTCOMES, rng.randint(2, 3))
        ws = [rng.uniform(0.2, 1.0) for _ in outs]
        ps = [round(w / sum(ws), 2) for w in ws]
        ps[-1] = round(1.0 - sum(ps[:-1]), 2)
        for o, pr in zip(outs, ps, strict=True):
            sub = (
                _tree(rng, depth - 1, counter)
                if rng.random() < 0.5
                else Node("leaf", payoff=float(rng.randrange(-50, 201, 5)))
            )
            chance.children.append((o, pr, sub))
        node.children.append((act, 1.0, chance))
    return node


def _value(node: Node) -> float:
    if node.kind == "leaf":
        return node.payoff
    if node.kind == "chance":
        return sum(p * _value(c) for _, p, c in node.children)
    return max(_value(c) for _, _, c in node.children)


def _dist(node: Node) -> dict[float, float]:
    """Payoff distribution under the optimal policy."""
    if node.kind == "leaf":
        return {node.payoff: 1.0}
    if node.kind == "chance":
        out: dict[float, float] = {}
        for _, p, c in node.children:
            for v, q in _dist(c).items():
                out[v] = out.get(v, 0.0) + p * q
        return out
    best = max(node.children, key=lambda ch: _value(ch[2]))
    return _dist(best[2])


def _render(node: Node, indent: str = "") -> list[str]:
    if node.kind == "leaf":
        return [f"{indent}payoff {node.payoff:g}"]
    if node.kind == "chance":
        lines = []
        for o, p, c in node.children:
            sub = _render(c, indent + "    ")
            lines.append(f"{indent}- with probability {p}: {o} ->")
            lines += sub
        return lines
    lines = [f"{indent}DECISION {node.label}: choose one"]
    for a, _, c in node.children:
        lines.append(f"{indent}  * {a} ->")
        lines += _render(c, indent + "      ")
    return lines


def _near_tie(node: Node) -> bool:
    """Any decision whose two best actions are within 1e-6: the optimal policy would be ambiguous."""
    if node.kind == "leaf":
        return False
    if node.kind == "decision" and len(node.children) >= 2:
        vals = sorted((_value(c) for _, _, c in node.children), reverse=True)
        if vals[0] - vals[1] < 1e-6:
            return True
    return any(_near_tie(c) for _, _, c in node.children)


def gen_tree(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    depth = 1 + (difficulty + 1) // 2
    root = _tree(rng, depth, [0])
    if root.kind != "decision":
        return []
    state = "DECISION TREE (payoffs in thousands; chance outcomes are independent):\n" + "\n".join(_render(root))
    if len(state) > 5500:
        return []
    group = stable_id("tree", state)
    vals = [(a, _value(c)) for a, _, c in root.children]
    ranked = sorted(vals, key=lambda x: -x[1])
    out = []
    if ranked[0][1] - ranked[1][1] >= 0.02 * max(1.0, abs(ranked[0][1])):
        keys = [a.replace(" ", "_") for a, _ in vals]
        q = Question(
            "best", "choice", f"At {root.label}, which action has the highest expected payoff, if every later decision is also made to maximise expected payoff?",
            ranked[0][0].replace(" ", "_"), {kk: a for kk, (a, _) in zip(keys, vals, strict=True)},
        )  # fmt: skip
        out.append(
            DecisionExample(
                stable_id(group, "best"), "ptree", "tree.best", state, (q,), difficulty, group, {"depth": depth}
            )
        )
    if _near_tie(root):
        return out
    dist = _dist(root)
    support = sorted(dist)
    x = rng.choice(support)
    p = sum(q for v, q in dist.items() if v >= x)
    if 0.0 < p < 1.0:
        realised = rng.choices(list(dist), weights=list(dist.values()))[0]
        q2 = Question(
            "reach",
            "noul",
            f"Every decision is made to maximise expected payoff. Will the final payoff be at least {x:g}?",
            float(realised >= x),
            target=round(p, 6),
        )
        out.append(
            DecisionExample(
                stable_id(group, "reach"), "ptree", "tree.reach", state, (q2,), difficulty, group, {"depth": depth}
            )
        )
    return out


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    # one diagnosis scenario yields up to 7 steps, a tree up to 2 questions: draw trees more often
    return gen_diagnose(rng, difficulty) if rng.random() < 0.25 else gen_tree(rng, difficulty)
