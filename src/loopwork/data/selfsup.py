"""Self-supervised decisions over real source text: the answer is whatever the file actually says.

Corpus: the Python standard library of the running interpreter (always present, PSF-licensed, real
code and prose). Tests and very large or tiny files are skipped. Different Python versions ship
different files, so the corpus version is recorded in `meta`.

- `text.masked`    choice  Which line was removed at `<MASK>`? Distractors are other lines of the
                           same file at the same indentation, so the indent is not a cue.
- `text.next`      noul    Does chunk B directly follow chunk A in the file (or come from later)?
- `text.samefile`  noul    Do two chunks come from the same file?

Difficulty: shorter windows (less context) and closer distractors at higher difficulty.
"""

from __future__ import annotations

import functools
import random
import sys
import sysconfig
from pathlib import Path

from loopwork.data.schema import DecisionExample, Question, split_of, stable_id


@functools.cache
def corpus() -> tuple[tuple[str, tuple[str, ...]], ...]:
    root = Path(sysconfig.get_paths()["stdlib"])
    out = []
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if any(part in {"test", "tests", "idlelib", "site-packages", "lib2to3", "turtledemo"} for part in p.parts):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lines = tuple(text.splitlines())
        if 80 <= len(lines) <= 6000:
            out.append((rel, lines))
    return tuple(out)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _good(line: str) -> bool:
    s = line.strip()
    return len(s) >= 12 and not s.startswith(("#", '"""', "'''")) and s not in {"pass", "return", "else:", "try:"}


def task_masked(rng: random.Random, difficulty: int, path: str, lines: tuple[str, ...]) -> tuple[str, Question] | None:
    window = (48, 32, 24, 16, 10)[difficulty - 1]
    counts: dict[str, int] = {}
    for ln in lines:
        counts[ln.strip()] = counts.get(ln.strip(), 0) + 1
    cands = [i for i in range(window, len(lines) - window) if _good(lines[i]) and counts[lines[i].strip()] == 1]
    if not cands:
        return None
    i = rng.choice(cands)
    lo, hi = i - window // 2, i + window // 2
    truth = lines[i].strip()
    near = 200 if difficulty >= 4 else len(lines)  # harder: distractors from nearby code
    pool = sorted(
        {
            lines[j].strip()
            for j in range(max(0, i - near), min(len(lines), i + near))
            if not lo <= j <= hi
            and _good(lines[j])
            and _indent(lines[j]) == _indent(lines[i])
            and lines[j].strip() != truth
        }
    )
    if len(pool) < 3:
        return None
    opts_text = [truth, *rng.sample(pool, 3)]
    rng.shuffle(opts_text)
    shown = [*lines[lo:i], " " * _indent(lines[i]) + "<MASK>", *lines[i + 1 : hi]]
    state = f"FILE {path} (lines {lo + 1}-{hi}):\n" + "\n".join(shown)
    keys = [f"line_{k}" for k in range(4)]
    opts = dict(zip(keys, (f"`{t}`" for t in opts_text), strict=True))
    return state, Question("line", "choice", "Which line was removed at `<MASK>`?", keys[opts_text.index(truth)], opts)


def task_next(rng: random.Random, difficulty: int, path: str, lines: tuple[str, ...]) -> tuple[str, Question] | None:
    size = (12, 10, 8, 6, 4)[difficulty - 1]
    if len(lines) < 6 * size:
        return None
    a = rng.randrange(0, len(lines) - 6 * size)
    follows = rng.random() < 0.5
    b = a + size if follows else rng.randrange(a + 2 * size, len(lines) - size)
    state = (
        f"FILE {path}\nCHUNK A:\n" + "\n".join(lines[a : a + size]) + "\n\nCHUNK B:\n" + "\n".join(lines[b : b + size])
    )
    q = Question(
        "follows",
        "noul",
        "Does chunk B start on the line right after chunk A ends?",
        float(follows),
        target=float(follows),
    )
    return state, q


def task_samefile(
    rng: random.Random, difficulty: int, path: str, lines: tuple[str, ...]
) -> tuple[str, Question] | None:
    size = (12, 10, 8, 6, 4)[difficulty - 1]
    files = corpus()
    same = rng.random() < 0.5
    split = split_of(stable_id("text", path))  # the other file comes from the same split: no leakage
    others = [ls for p, ls in files if p != path and split_of(stable_id("text", p)) == split]
    other_lines = lines if same else rng.choice(others)
    a = rng.randrange(0, len(lines) - size)
    b = rng.randrange(0, len(other_lines) - size)
    if same and abs(a - b) < 2 * size:
        return None
    state = "CHUNK A:\n" + "\n".join(lines[a : a + size]) + "\n\nCHUNK B:\n" + "\n".join(other_lines[b : b + size])
    return state, Question(
        "same_file", "noul", "Do chunks A and B come from the same source file?", float(same), target=float(same)
    )


TASKS = {"text.masked": task_masked, "text.next": task_next, "text.samefile": task_samefile}


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    files = corpus()
    if not files:
        return []
    path, lines = rng.choice(files)
    task = rng.choice(sorted(TASKS))
    res = TASKS[task](rng, difficulty, path, lines)
    if res is None:
        return []
    state, q = res
    group = stable_id("text", path)  # one file never lands in both splits
    meta = {"file": path, "python": f"{sys.version_info.major}.{sys.version_info.minor}"}
    return [DecisionExample(stable_id(group, task, state), "text", task, state, (q,), difficulty, group, meta)]
