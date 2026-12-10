"""Needle in a haystack: find one planted piece of code in a large synthetic repository.

Each repository is a multi-package Python project (api/, core/, services/, storage/, jobs/, utils/)
built from realistic blocks: argument guards that raise, retry loops, config reads, event emits,
cross-module calls, aggregation loops, file writes, logging. Files also carry the volatile content
real repos have (license headers, generated-on timestamps, build ids, versions, TODOs, free-text log
messages), which the `normalize.preview` / `normalize.volatile` views strip before the model sees it.

One needle is planted with a unique combination of structure and name, plus near-misses that share
part of it (the same error raised outside a retry loop, the same event noun with another verb, a
sibling config key). The answer is known by construction and re-checked against the index.

Search runs in steps, as jevgrep does, each step its own decision:

- `hay.file`      choice  Which file has the needle? Evidence: skeleton previews of candidate files.
- `hay.function`  choice  Which function in that file? Evidence: the file, volatile content removed.
- `hay.present`   noul    Is the needle anywhere in these files? (half the time it is not)
- `hay.count`     choice  How many of these files raise / emit / read X? (0, 1, 2, 3 or more)

Needles: an error raised after all retries fail; an emitted event; a config key read; a call to a
specific helper. Difficulty: more candidate files and more near-misses.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from loopwork.data.codebase import DOMAINS, VERBS
from loopwork.data.normalize import preview, volatile
from loopwork.data.schema import DecisionExample, Question, stable_id

SUBPKGS = ("api", "core", "services", "storage", "jobs", "utils")
ERR_FORMS = ("{N}Error", "{N}NotFound", "Invalid{N}", "{N}Timeout", "{N}Conflict", "{N}Rejected")
PAST = {"compute": "computed", "adjust": "adjusted", "scale": "scaled", "merge": "merged", "score": "scored",
        "apply": "applied", "settle": "settled", "derive": "derived", "rank": "ranked", "clamp": "clamped",
        "count": "counted", "pack": "packed"}  # fmt: skip
KEY_SUFFIX = ("timeout", "limit", "retries", "batch_size", "interval", "threshold", "ttl", "region")
CLIENT_OPS = ("send", "fetch", "submit", "sync", "push", "load")
TRANSIENT = ("TimeoutError", "ConnectionError", "OSError")
PEOPLE = ("alice", "bob", "chen", "dana", "eli", "fatima", "goran", "hiro")
CHARGE_WORDS = ("failed", "timed out", "was rejected", "is stale", "could not be found", "looks inconsistent")


def _cap(noun: str) -> str:
    return "".join(p.capitalize() for p in noun.split("_"))


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def _prose(rng: random.Random, noun: str) -> str:
    """A free-text message with the volatile bits real logs have (ids, dates, numbers)."""
    bits = [
        f"{noun} {rng.choice(CHARGE_WORDS)}",
        rng.choice(
            [
                "",
                f" for request {_hex(rng, 8)}",
                f" at 2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                f" after {rng.randint(2, 900)} ms",
            ]
        ),
        rng.choice(["", ", please retry", ", contact support", " (see runbook)"]),
    ]
    return "".join(bits)


@dataclass(slots=True)
class HFunc:
    name: str
    path: str
    noun: str
    params: list[str]
    body: list[str]  # lines, indented relative to the def body
    tags: set[tuple[str, str]] = field(default_factory=set)
    imports: set[tuple[str, str]] = field(default_factory=set)  # (module path, name)


@dataclass(slots=True)
class Hay:
    pkg: str
    nouns: list[str]
    errors: list[str]
    funcs: list[HFunc]
    files: list[str]  # module paths like "billing_42/services/invoice.py"

    def in_file(self, path: str) -> list[HFunc]:
        return [f for f in self.funcs if f.path == path]

    def matching(self, tag: tuple[str, str]) -> list[HFunc]:
        return [f for f in self.funcs if tag in f.tags]


# ---------------------------------------------------------------------------------------- blocks


def block_guard(rng: random.Random, fn: HFunc, err: str) -> None:
    p = fn.params[0]
    fn.body += [f"if not {p}:", f'    raise {err}("{_prose(rng, fn.noun)}")']
    fn.tags |= {("raises", err), ("raises_guard", err)}
    fn.imports.add(("errors", err))


def block_retry(rng: random.Random, fn: HFunc, err: str) -> None:
    if "client" not in fn.params:
        fn.params.append("client")
    p, op, exc = fn.params[0], rng.choice(CLIENT_OPS), rng.choice(TRANSIENT)
    fn.body += [
        f"for attempt in range({rng.randint(2, 6)}):",
        "    try:",
        f"        response = client.{op}({p})",
        "        break",
        f"    except {exc}:",
        f'        logger.warning("{_prose(rng, fn.noun)} (attempt %d)", attempt)',
        "else:",
        f'    raise {err}("{_prose(rng, fn.noun)}")',
    ]
    fn.tags |= {("raises", err), ("raises_retry", err), ("retry", ""), ("client_op", op)}
    fn.imports.add(("errors", err))


def block_config(rng: random.Random, fn: HFunc, key: str) -> None:
    fn.body.append(f'{key.rsplit("_", maxsplit=1)[-1]}_setting = settings["{key}"]')
    fn.tags.add(("reads_config", key))
    fn.imports.add(("config", "settings"))


def block_emit(rng: random.Random, fn: HFunc, event: str) -> None:
    fn.body.append(f'emit("{event}", {fn.params[0]})')
    fn.tags.add(("emits", event))
    fn.imports.add(("events", "emit"))


def block_call(rng: random.Random, fn: HFunc, callee: HFunc) -> None:
    fn.body.append(f"{callee.noun}_result = {callee.name}({fn.params[0]})")
    fn.tags.add(("calls", callee.name))
    if callee.path != fn.path:
        fn.imports.add((callee.path, callee.name))


def block_loop(rng: random.Random, fn: HFunc) -> None:
    attr = rng.choice(["amount", "weight", "size", "count", "score", "duration"])
    fn.body += ["total = 0", f"for item in {fn.params[0]}:", f"    total += item.{attr}"]
    fn.tags.add(("aggregates", attr))


def block_log(rng: random.Random, fn: HFunc) -> None:
    fn.body.append(f'logger.{rng.choice(["info", "debug"])}("{_prose(rng, fn.noun)}")')


def block_write(rng: random.Random, fn: HFunc) -> None:
    if "path" not in fn.params:
        fn.params.append("path")
    fn.body += ['with open(path, "w") as fh:', f"    fh.write(str({fn.params[0]}))"]
    fn.tags.add(("writes_file", ""))


# ---------------------------------------------------------------------------------------- repo


def make_hay(rng: random.Random, difficulty: int) -> Hay:
    domain = rng.choice(sorted(DOMAINS))
    nouns = list(DOMAINS[domain][0])
    pkg = f"{domain}_{rng.randint(10, 99)}"
    errors = sorted({rng.choice(ERR_FORMS).format(N=_cap(n)) for n in nouns for _ in range(2)})
    n_files = 6 + 4 * difficulty + rng.randint(0, 3)
    files: list[str] = []
    while len(files) < n_files:
        path = f"{pkg}/{rng.choice(SUBPKGS)}/{rng.choice(nouns)}{rng.choice(['', '_utils', '_service', '_store', '_api', '_jobs'])}.py"
        if path not in files:
            files.append(path)
    funcs: list[HFunc] = []
    names: set[str] = set()
    for path in files:
        for _ in range(rng.randint(3, 6)):
            noun = rng.choice(nouns)
            name = f"{rng.choice(VERBS)}_{noun}"
            while name in names:
                name = f"{rng.choice(VERBS)}_{noun}_{rng.choice(['batch', 'all', 'one', 'safe', 'v2', 'fast'])}"
            names.add(name)
            fn = HFunc(name, path, noun, [noun], [])
            for _ in range(rng.randint(1, 3)):
                kind = rng.choice(["guard", "config", "emit", "call", "loop", "log", "write", "retry"])
                if kind == "guard":
                    block_guard(rng, fn, rng.choice(errors))
                elif kind == "retry":
                    block_retry(rng, fn, rng.choice(errors))
                elif kind == "config":
                    block_config(rng, fn, f"{rng.choice(nouns)}_{rng.choice(KEY_SUFFIX)}")
                elif kind == "emit":
                    block_emit(rng, fn, f"{rng.choice(nouns)}.{PAST[rng.choice(VERBS)]}")
                elif kind == "call" and funcs:
                    block_call(rng, fn, rng.choice(funcs))
                elif kind == "loop":
                    block_loop(rng, fn)
                elif kind == "write":
                    block_write(rng, fn)
                else:
                    block_log(rng, fn)
            funcs.append(fn)
    return Hay(pkg, nouns, errors, funcs, files)


def _module(path: str) -> str:
    return path.removesuffix(".py").replace("/", ".")


def render_file(hay: Hay, path: str, rng: random.Random) -> str:
    """Raw source, volatile content included (headers, build ids, TODOs, messages)."""
    fns = hay.in_file(path)
    imports: dict[str, set[str]] = {}
    for f in fns:
        for mod, name in f.imports:
            target = f"{hay.pkg}.{mod}" if "/" not in mod else _module(mod)
            if target != _module(path):
                imports.setdefault(target, set()).add(name)
    year = rng.randint(2019, 2026)
    head = [
        f"# Copyright (c) {year} {_cap(hay.pkg.split('_')[0])} Systems Ltd. All rights reserved.",
        f"# Generated {year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00Z by build {_hex(rng, 10)}",
        f'"""{_cap(path.rsplit("/", 1)[-1].removesuffix(".py"))} helpers."""',
        "",
        "import logging",
        *(f"from {m} import {', '.join(sorted(n))}" for m, n in sorted(imports.items())),
        "",
        f'__version__ = "{rng.randint(0, 4)}.{rng.randint(0, 30)}.{rng.randint(0, 99)}"',
        f'BUILD_ID = "{_hex(rng, 12)}"',
        "logger = logging.getLogger(__name__)",
    ]
    parts = ["\n".join(head)]
    for f in fns:
        lines = [
            f"def {f.name}({', '.join(f.params)}):",
            f'    """{f.name.split("_")[0].capitalize()} the {f.noun}."""',
        ]
        if rng.random() < 0.3:
            lines.append(f"    # TODO({rng.choice(PEOPLE)}): revisit after the {rng.randint(2019, 2026)} migration")
        lines += [f"    {ln}" for ln in f.body]
        lines.append(f"    return {f.params[0]}")
        parts.append("\n".join(lines))
    return "\n\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------- needles


def plant(hay: Hay, rng: random.Random, difficulty: int) -> tuple[tuple[str, str], str, HFunc] | None:
    """Plant one needle and its near-misses; returns (tag, query, needle function)."""
    kind = rng.choice(["raises_retry", "emits", "reads_config", "calls"])
    needle = rng.choice(hay.funcs)
    others = [f for f in hay.funcs if f is not needle]
    n_near = 1 + difficulty // 2
    if kind == "raises_retry":
        free = [e for e in hay.errors if not hay.matching(("raises_retry", e))]
        if not free:
            return None
        err = rng.choice(free)
        block_retry(rng, needle, err)
        for f in rng.sample(others, min(n_near, len(others))):
            block_guard(rng, f, err)  # same error, but not after retries
        tag, query = ("raises_retry", err), f"Where is `{err}` raised after all retry attempts have failed?"
    elif kind == "emits":
        noun = needle.noun
        verbs = [v for v in PAST.values() if not hay.matching(("emits", f"{noun}.{v}"))]
        if len(verbs) < 2:
            return None
        verb, *near_verbs = rng.sample(verbs, min(len(verbs), 1 + n_near))
        block_emit(rng, needle, f"{noun}.{verb}")
        for f, v in zip(rng.sample(others, len(near_verbs)), near_verbs, strict=True):
            block_emit(rng, f, f"{noun}.{v}")  # same noun, other verb
        tag, query = ("emits", f"{noun}.{verb}"), f"Which function emits the `{noun}.{verb}` event?"
    elif kind == "reads_config":
        keys = [f"{needle.noun}_{s}" for s in KEY_SUFFIX if not hay.matching(("reads_config", f"{needle.noun}_{s}"))]
        if len(keys) < 2:
            return None
        key, *near = rng.sample(keys, min(len(keys), 1 + n_near))
        block_config(rng, needle, key)
        for f, k in zip(rng.sample(others, len(near)), near, strict=True):
            block_config(rng, f, k)  # sibling key
        tag, query = ("reads_config", key), f"Where is the `{key}` setting read?"
    else:
        uncalled = [f for f in others if not hay.matching(("calls", f.name)) and f.path != needle.path]
        if not uncalled:
            return None
        callee = rng.choice(uncalled)
        block_call(rng, needle, callee)
        tag, query = ("calls", callee.name), f"Where is `{callee.name}` called?"
    if len(hay.matching(tag)) != 1:
        return None
    return tag, query, needle


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    hay = make_hay(rng, difficulty)
    res = plant(hay, rng, difficulty)
    if res is None:
        return []
    tag, query, needle = res
    render_rng = random.Random(rng.random())
    raw = {p: render_file(hay, p, render_rng) for p in hay.files}
    previews = {p: preview(src) for p, src in raw.items()}
    budget = 5500
    group = stable_id("hay", hay.pkg, query, rng.random())
    meta = {"tag": list(tag), "needle": needle.name, "file": needle.path, "files_in_repo": len(hay.files)}
    out: list[DecisionExample] = []

    def candidates(include_needle: bool, k: int) -> list[str]:
        near = [
            f.path
            for f in hay.funcs
            if f is not needle and any(t[1] == tag[1] or t[1].split(".")[0] == tag[1].split(".")[0] for t in f.tags)
        ]
        pool = list(dict.fromkeys([*rng.sample(near, len(near)), *rng.sample(hay.files, len(hay.files))]))
        pool = [p for p in pool if p != needle.path]
        chosen = [needle.path] if include_needle else []
        used = sum(len(previews[p]) for p in chosen)
        for p in pool:
            if len(chosen) >= k:
                break
            if used + len(previews[p]) <= budget:
                chosen.append(p)
                used += len(previews[p])
        rng.shuffle(chosen)
        return chosen

    def show(paths: list[str]) -> str:
        return (
            f"REPOSITORY {hay.pkg} ({len(hay.files)} files; previews of {len(paths)}: structure lines only)\n\n"
            + "\n\n".join(f"=== {p} ===\n{previews[p].rstrip()}" for p in paths)
        )

    k = 3 + difficulty * 2
    files = candidates(True, k)
    if len(files) >= 3:
        opts = {p: p for p in files}
        q = Question("file", "choice", f"{query} Which file?", needle.path, opts)
        out.append(
            DecisionExample(stable_id(group, "file"), "hay", "hay.file", show(files), (q,), difficulty, group, meta)
        )

    fn_names = [f.name for f in hay.in_file(needle.path)]
    if len(fn_names) >= 2:
        state = f"FILE {needle.path} from {hay.pkg}\n\n{volatile(raw[needle.path]).rstrip()}"
        q = Question("function", "choice", f"{query} Which function?", needle.name, {n: f"`{n}`" for n in fn_names})
        out.append(DecisionExample(stable_id(group, "fn"), "hay", "hay.function", state, (q,), difficulty, group, meta))

    present = rng.random() < 0.5
    files = candidates(present, k)
    if len(files) >= 2:
        instr = query.replace("Where is", "Is").replace("Which function emits", "Does any function emit").rstrip("?")
        q = Question("present", "noul", f"{instr} anywhere in these files?", float(present), target=float(present))
        out.append(
            DecisionExample(
                stable_id(group, "present"), "hay", "hay.present", show(files), (q,), difficulty, group, meta
            )
        )

    # counts cover the needle's whole family (near-misses included), so answers spread over 0..3+
    if tag[0] == "raises_retry":
        kind, prefix, what = "raises", tag[1], f"raise `{tag[1]}` (anywhere, after retries or not)"
    elif tag[0] == "emits":
        noun = tag[1].split(".")[0]
        kind, prefix, what = "emits", f"{noun}.", f"emit an event whose name starts with `{noun}.`"
    elif tag[0] == "reads_config":
        noun = needle.noun
        kind, prefix, what = "reads_config", f"{noun}_", f"read a setting whose key starts with `{noun}_`"
    else:
        kind, prefix, what = "calls", tag[1], f"call `{tag[1]}`"
    files = candidates(rng.random() < 0.7, k)

    def hit(f: HFunc) -> bool:
        return any(
            t == kind and (v == prefix or (prefix.endswith((".", "_")) and v.startswith(prefix))) for t, v in f.tags
        )

    n = len({f.path for f in hay.funcs if f.path in files and hit(f)})
    keys = ["zero", "one", "two", "three_plus"]
    texts = ["None of them.", "Exactly one.", "Exactly two.", "Three or more."]
    q = Question(
        "count", "choice", f"How many of these files {what}?", keys[min(n, 3)], dict(zip(keys, texts, strict=True))
    )
    out.append(
        DecisionExample(stable_id(group, "count"), "hay", "hay.count", show(files), (q,), difficulty, group, meta)
    )
    return out
