"""Held-out decisions on real open-source codebases: does training on synthetic code transfer?

Test split only (pinned in `meta["split"]`); `iter_examples` refuses this family for train. The
repos below are permissively licensed and pinned to a commit. They are only read: files go through
`ast.parse` and history through `git log`, nothing from them is executed or imported.

Every answer is known for sure:

- `real.locate`     choice  A commit with this message changed exactly one package source file: which?
                            (from git history; the jevgrep folder -> file step)
- `real.docstring`  choice  Which of these functions does this docstring describe? Docstrings are
                            removed from the code shown and the function's own name is redacted.
                            (from the source; "find code by asking what it does")
- `real.calls`      noul    Does `f` reach `g` through calls by name to functions defined in this file?
                            "No" only when `g` is never named anywhere in `f`'s in-file call closure.
                            Functions outside the closure have their bodies elided (masking).
- `real.masked`     choice  Which line was removed at `<MASK>`? (same as `text.masked`)
- `real.find`       choice  Which file raises / catches `X`? Exactly one does; files that mention `X`
                            in the other role are the near-misses. Evidence: skeleton previews with
                            volatile content removed (the counterpart of the synthetic `hay.file`).
- `real.clone`, `real.alpha`  the `loopwork.data.structure` tasks on these repos' functions.

Each maps to a synthetic training task (`code.locate`, `code.calls`, `code.masked`, `text.masked`),
so the gap between synthetic and real accuracy measures transfer. Caveat: the base model may have
seen these repos in pre-training, so compare a trained model against the base model on the same
items, not against chance.
"""

from __future__ import annotations

import ast
import functools
import os
import random
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from loopwork.data import structure
from loopwork.data.normalize import preview, volatile
from loopwork.data.schema import DecisionExample, Question, stable_id
from loopwork.data.selfsup import task_masked as _text_masked

REPOS: tuple[tuple[str, str, str], ...] = (
    # (github repo, pinned commit, package source dir)
    ("psf/requests", "76dfda3dbbe33933fa68700320ad889a3b97aa6a", "src/requests"),
    ("pallets/click", "656c391b60c93f2cb052967f7e9c66a8d678900d", "src/click"),
    ("pallets/flask", "49943b5a94413a530761350f04e896f76e8d620e", "src/flask"),
    ("encode/httpx", "e347fb5e93b91f7cf63a575f595f33db8d90fe20", "httpx"),
    ("python-attrs/attrs", "024bf0140284fa1c8134d3b0e2d950438c54ee4a", "src/attr"),
    ("Textualize/rich", "3a109ccdffe5b2d0e30684a304fbd388e99ce57b", "rich"),
    ("more-itertools/more-itertools", "f661ed5adececb4dae2a94da964060aedcbf62c0", "more_itertools"),
    ("python-jsonschema/jsonschema", "c17aa66023580f5cdf901a11009984427c62f4d9", "jsonschema"),
)
_SKIP_SUBJECT = re.compile(r"^(merge|bump|release|prepare|version|v?\d+\.\d+|update changelog|pre-commit)", re.I)


def cache_dir() -> Path:
    return Path(os.environ.get("LOOPWORK_REALCODE_DIR", "data/realcode"))


def fetch(root: Path | None = None) -> list[Path]:
    """Clone each repo (history without file contents, then the pinned tree) into the cache."""
    root = root or cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for repo, sha, _ in REPOS:
        dest = root / repo.replace("/", "__")
        if not (dest / ".git").exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--filter=blob:none",
                    "--no-checkout",
                    f"https://github.com/{repo}.git",
                    str(dest),
                ],
                check=True,
            )
        subprocess.run(
            ["git", "-C", str(dest), "-c", "advice.detachedHead=false", "checkout", "--quiet", sha], check=True
        )
        out.append(dest)
    return out


@dataclass(slots=True)
class Fn:
    qual: str
    name: str
    path: str
    start: int  # 0-based line index of `def`
    end: int  # exclusive
    doc_lines: tuple[int, int] | None
    doc: str | None
    calls: set[str] = field(default_factory=set)  # bare-name calls
    names: set[str] = field(default_factory=set)  # every bare name referenced
    top_level: bool = False


@dataclass(slots=True)
class Repo:
    name: str
    files: dict[str, tuple[str, ...]]  # package-relative .py path -> lines
    fns: list[Fn]
    commits: list[tuple[str, str, str]]  # (sha, subject, the one package file it changed)


def _index_file(path: str, lines: tuple[str, ...]) -> list[Fn]:
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return []
    out: list[Fn] = []

    def visit(node: ast.AST, prefix: str, top: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                doc = ast.get_docstring(child)
                dl = None
                if doc and isinstance(child.body[0], ast.Expr):
                    dl = (child.body[0].lineno - 1, child.body[0].end_lineno or child.body[0].lineno)
                start = min([child.lineno, *(d.lineno for d in child.decorator_list)]) - 1
                fn = Fn(
                    f"{prefix}{child.name}",
                    child.name,
                    path,
                    start,
                    child.end_lineno or child.lineno,
                    dl,
                    doc,
                    top_level=top,
                )
                for sub in ast.walk(child):
                    if isinstance(sub, ast.Name):
                        fn.names.add(sub.id)
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        fn.calls.add(sub.func.id)
                out.append(fn)
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.", False)

    visit(tree, "", True)
    return out


#: Local checkouts registered with `register_local` (name -> path); read at HEAD, every tracked .py file.
LOCAL: dict[str, Path] = {}
_SKIP_DIRS = re.compile(r"(^|/)(tests?|testing|docs?|examples?|migrations|scripts?|vendor|third_party|build|dist)/")


def register_local(path: Path, name: str | None = None) -> str:
    """Make a local git checkout available to the task functions (as `local/<name>`)."""
    key = f"local/{name or path.resolve().name}"
    LOCAL[key] = path.resolve()
    return key


def _local_files(dest: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(dest), "ls-files", "*.py"], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return sorted(
        f for f in out if not _SKIP_DIRS.search(f) and not Path(f).name.startswith(("test_", "conftest", "setup.py"))
    )


@functools.cache
def load_repo(repo: str) -> Repo:
    files: dict[str, tuple[str, ...]] = {}
    if repo in LOCAL:
        dest, sha, pkg = LOCAL[repo], "HEAD", ""
        for rel in _local_files(dest):
            p = dest / rel
            if p.is_file():
                files[rel] = tuple(p.read_text(encoding="utf-8", errors="replace").splitlines())
    else:
        sha, pkg = next((s, p) for r, s, p in REPOS if r == repo)
        dest = cache_dir() / repo.replace("/", "__")
        if not (dest / ".git").exists():
            raise FileNotFoundError(f"{dest} missing: run `uv run loopwork data fetch-real` first")
        for p in sorted((dest / pkg).rglob("*.py")):
            rel = p.relative_to(dest).as_posix()
            if "/tests/" in f"/{rel}" or p.name.startswith("test_"):
                continue
            files[rel] = tuple(p.read_text(encoding="utf-8", errors="replace").splitlines())
    fns = [fn for rel, lines in files.items() for fn in _index_file(rel, lines)]
    log = subprocess.run(
        ["git", "-C", str(dest), "log", "--no-merges", "--format=%x00%H%x01%s", "--name-only", sha],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    commits = []
    for block in log.split("\x00")[1:]:
        head, _, names = block.partition("\n")
        csha, _, subject = head.partition("\x01")
        touched = {
            n.strip()
            for n in names.splitlines()
            if n.strip().startswith(f"{pkg}/" if pkg else "") and n.strip().endswith(".py")
        }
        if (
            len(touched) == 1
            and (t := touched.pop()) in files
            and len(subject) >= 15
            and not _SKIP_SUBJECT.match(subject)
        ):
            commits.append((csha, subject, t))
    return Repo(repo, files, fns, commits)


def _outline(repo: Repo, path: str, limit: int = 18) -> str:
    names = [f.qual for f in repo.fns if f.path == path and f.qual.count(".") <= 1]
    more = f", ... (+{len(names) - limit})" if len(names) > limit else ""
    return f"  {path}: {', '.join(names[:limit]) or '(no functions)'}{more}"


def task_locate(repo: Repo, rng: random.Random, difficulty: int) -> tuple[str, Question, str] | None:
    if not repo.commits:
        return None
    csha, subject, truth = rng.choice(repo.commits)
    n_opts = min(len(repo.files), 2 + difficulty * 2)
    others = rng.sample([p for p in repo.files if p != truth], n_opts - 1)
    paths = sorted([truth, *others])
    state = f"REPOSITORY {repo.name} (outline: file: functions)\n" + "\n".join(_outline(repo, p) for p in paths)
    opts = {p: f"Changed {p}" for p in paths}
    instr = f'A commit with the message "{subject}" changed exactly one of these source files. Which one?'
    return state, Question("file", "choice", instr, truth, opts), f"locate:{csha}"


def _fn_source(repo: Repo, fn: Fn, *, drop_doc: bool, max_lines: int) -> str:
    lines = list(repo.files[fn.path][fn.start : fn.end])
    if drop_doc and fn.doc_lines:
        a, b = fn.doc_lines
        del lines[a - fn.start : b - fn.start]
    if len(lines) > max_lines:
        indent = " " * (len(lines[-1]) - len(lines[-1].lstrip()))
        lines = [*lines[:max_lines], f"{indent}...  # {len(lines) - max_lines} more lines"]
    return "\n".join(lines)


def task_docstring(repo: Repo, rng: random.Random, difficulty: int) -> tuple[str, Question, str] | None:
    def first_sentence(doc: str) -> str:
        return re.split(r"(?<=[.!?])\s|\n\n", doc.strip(), maxsplit=1)[0].replace("\n", " ")

    pool = [f for f in repo.fns if f.doc and len(first_sentence(f.doc).split()) >= 6 and f.end - f.start >= 4]
    if len(pool) < 4:
        return None
    fn = rng.choice(pool)
    same_file = [f for f in pool if f.path == fn.path and f is not fn]
    src_pool = same_file if difficulty >= 3 and len(same_file) >= 3 else [f for f in pool if f is not fn]
    cands = [fn, *rng.sample(src_pool, 3)]
    rng.shuffle(cands)
    desc = re.sub(rf"\b{re.escape(fn.name)}\b", "<this function>", first_sentence(fn.doc or ""))
    max_lines = (40, 32, 24, 18, 14)[difficulty - 1]
    keys = [f"fn_{i}" for i in range(4)]
    blocks = [
        f"--- {keys[i]} ({c.path}) ---\n{_fn_source(repo, c, drop_doc=True, max_lines=max_lines)}"
        for i, c in enumerate(cands)
    ]
    state = f"REPOSITORY {repo.name}: four functions, docstrings removed.\n\n" + "\n\n".join(blocks)
    opts = {k: f"{k}: {c.qual}" for k, c in zip(keys, cands, strict=True)}
    instr = f'Which function does this docstring describe: "{desc}"'
    return state, Question("function", "choice", instr, keys[cands.index(fn)], opts), f"doc:{fn.path}:{fn.qual}"


def task_calls(repo: Repo, rng: random.Random, difficulty: int) -> tuple[str, Question, str] | None:
    by_file: dict[str, dict[str, Fn]] = {}
    for f in repo.fns:
        if f.top_level:
            by_file.setdefault(f.path, {})[f.name] = f
    files = [p for p, d in by_file.items() if len(d) >= 4]
    if not files:
        return None
    path = rng.choice(files)
    local = by_file[path]

    def closure(name: str) -> set[str]:
        seen, todo = set(), [name]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo.extend(c for c in local[n].calls if c in local)
        return seen

    roots = [n for n in local if len(closure(n)) >= 2]
    if not roots:
        return None
    f = rng.choice(roots)
    reach = closure(f) - {f}
    named = set().union(*(local[n].names for n in closure(f)))
    unrelated = [n for n in local if n not in reach and n != f and n not in named]
    yes = not unrelated or rng.random() < 0.5
    g = rng.choice(sorted(reach)) if yes else rng.choice(unrelated)
    keep = closure(f) | {g}
    parts = []
    for fn in sorted(local.values(), key=lambda x: x.start):
        if fn.name in keep:
            parts.append(_fn_source(repo, fn, drop_doc=False, max_lines=10_000))
        else:
            head = repo.files[path][fn.start].rstrip()
            parts.append(f"{head}\n    ...")
    state = f"FILE {path} from {repo.name} (top-level functions; bodies not involved are elided)\n\n" + volatile(
        "\n\n".join(parts)
    )
    if len(state) > 6000:  # stays under the 2048-token SFT max_length with the question
        return None
    instr = f"Considering only calls by name to functions defined in this file, does `{f}` ever call `{g}`, directly or through other such functions?"
    return state, Question("reaches", "noul", instr, float(yes), target=float(yes)), f"calls:{path}:{f}:{g}"


def task_masked(repo: Repo, rng: random.Random, difficulty: int) -> tuple[str, Question, str] | None:
    path = rng.choice([p for p, ls in repo.files.items() if len(ls) >= 80] or list(repo.files))
    res = _text_masked(rng, difficulty, f"{repo.name}/{path}", repo.files[path])
    return None if res is None else (res[0], res[1], f"masked:{path}:{res[0][:200]}")


def _raise_names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Exception names raised and caught (by bare or dotted name) in a module."""
    raised: set[str] = set()
    caught: set[str] = set()

    def name_of(node: ast.AST | None) -> str | None:
        if isinstance(node, ast.Call):
            node = node.func
        if isinstance(node, ast.Attribute):
            return node.attr
        return node.id if isinstance(node, ast.Name) else None

    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and (n := name_of(node.exc)):
            raised.add(n)
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            for t in node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]:
                if n := name_of(t):
                    caught.add(n)
    return raised, caught


@functools.cache
def _find_index(repo_name: str) -> tuple[dict[str, str], dict[str, tuple[set[str], set[str]]]]:
    repo = load_repo(repo_name)
    previews: dict[str, str] = {}
    sites: dict[str, tuple[set[str], set[str]]] = {}
    for path, lines in repo.files.items():
        src = "\n".join(lines)
        try:
            sites[path] = _raise_names(ast.parse(src))
        except SyntaxError:
            continue
        previews[path] = preview(src)
    return previews, sites


def task_find(repo: Repo, rng: random.Random, difficulty: int) -> tuple[str, Question, str] | None:
    """The real-code counterpart of `hay.file`: which file raises / catches X (exactly one does)?

    Real files are long, so each candidate is shown as a window of its preview, as a search tool
    would: the true file around its raise/except line, near-miss files (that mention X in another
    role: import, catch vs raise) around that mention, other files at a random spot.
    """
    previews, sites = _find_index(repo.name)
    mode = rng.choice(["raises", "catches"])
    idx = 0 if mode == "raises" else 1
    where: dict[str, list[str]] = {}
    for path, pair in sites.items():
        for name in pair[idx]:
            if name not in {"Exception", "BaseException"}:
                where.setdefault(name, []).append(path)
    unique = sorted((n, ps[0]) for n, ps in where.items() if len(ps) == 1)
    if not unique:
        return None
    name, truth = rng.choice(unique)
    word = re.compile(rf"\b{re.escape(name)}\b")
    role = re.compile(
        rf"\braise\b.*\b{re.escape(name)}\b" if mode == "raises" else rf"\bexcept\b.*\b{re.escape(name)}\b"
    )
    window = (40, 32, 26, 22, 18)[difficulty - 1]

    def cut(path: str, pattern: re.Pattern[str] | None) -> str | None:
        lines = previews[path].splitlines()
        hits = [i for i, ln in enumerate(lines) if pattern and pattern.search(ln)]
        if pattern is not None and not hits:
            return None
        centre = rng.choice(hits) if hits else rng.randrange(len(lines) or 1)
        lo = max(0, min(centre - rng.randint(window // 4, 3 * window // 4), len(lines) - window))
        body = "\n".join(lines[lo : lo + window])
        return f"=== {path} (preview lines {lo + 1}-{min(lo + window, len(lines))} of {len(lines)}) ===\n{body}"

    first = cut(truth, role)
    if first is None:
        return None
    near = [p for p, pair in sites.items() if p != truth and name in (pair[0] | pair[1])]
    rest = [p for p in previews if p != truth and p not in near]
    rng.shuffle(near)
    rng.shuffle(rest)
    blocks, used = {truth: first}, len(first)
    for p in [*near, *rest]:
        if len(blocks) >= 3 + 2 * difficulty:
            break
        b = cut(p, word if p in near else None)
        if b is not None and used + len(b) <= 5500:
            blocks[p] = b
            used += len(b)
    if len(blocks) < 3:
        return None
    order = list(blocks)
    rng.shuffle(order)
    state = f"REPOSITORY {repo.name} (windows of structure-only previews of {len(order)} files)\n\n" + "\n\n".join(
        blocks[p] for p in order
    )
    verb = "raises" if mode == "raises" else "catches (in an `except` clause)"
    q = Question("file", "choice", f"Which file {verb} `{name}`?", truth, {p: p for p in order})
    return state, q, f"find:{mode}:{name}"


def task_structure(repo: Repo, rng: random.Random, difficulty: int) -> tuple[str, Question, str] | None:
    """`struct.clone` / `struct.alpha` on this repo's functions (trained on the stdlib only)."""
    by_file: dict[str, list[str]] = {}
    for fn in repo.fns:
        if 5 <= fn.end - fn.start <= 30:
            by_file.setdefault(fn.path, []).append("\n".join(repo.files[fn.path][fn.start : fn.end]))
    files = [p for p, fs in by_file.items() if len(fs) >= 4]
    if not files:
        return None
    path = rng.choice(files)
    label = f"{repo.name}/{path}"
    exs = structure.make(rng, difficulty, label, by_file[path], family="realcode", prefix="real", group=label, meta={})
    if not exs:
        return None
    ex = exs[0]
    return ex.state, ex.questions[0], f"{ex.task}:{path}:{ex.state[:300]}"


TASKS = {
    "real.locate": task_locate,
    "real.docstring": task_docstring,
    "real.calls": task_calls,
    "real.masked": task_masked,
    "real.find": task_find,
    "real.structure": task_structure,  # emits real.clone / real.alpha
}


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    return generate_from(rng, difficulty, rng.choice(REPOS)[0])


def generate_from(rng: random.Random, difficulty: int, repo_name: str) -> list[DecisionExample]:
    repo = load_repo(repo_name)
    task = rng.choice(sorted(TASKS))
    res = TASKS[task](repo, rng, difficulty)
    if res is None:
        return []
    state, q, key = res
    if task == "real.structure":
        task = key.split(":", 1)[0]
    group = stable_id("real", repo.name, key)
    meta = {"repo": repo.name, "split": "test"}
    return [DecisionExample(stable_id(group, task), "realcode", task, state, (q,), difficulty, group, meta)]
