"""Structure-only decisions: the same code under different names, or not?

Labels come from comparing canonical ASTs: every non-builtin identifier renamed by order of first
appearance, every literal replaced by its type, docstrings dropped. Two functions with the same
canonical form have the same structure no matter what names, messages or magic numbers they use.

- `struct.clone`  noul    Function A (as written) and function B (renamed, new literals, reformatted):
                          same structure? Negatives carry one structural edit (a flipped comparison,
                          swapped or deleted statement, and/or swap, dropped argument, swapped
                          branches). The label is the canonical comparison, not the edit we intended.
- `struct.alpha`  choice  Which of these functions is this anonymised code (`normalize.anonymous`)?

Training uses functions from the Python standard library (`selfsup.corpus`); the realcode held-out
family asks the same questions about the pinned real repositories.
"""

from __future__ import annotations

import ast
import copy
import functools
import random
import textwrap
from collections.abc import Sequence

from loopwork.data.normalize import KEEP_NAMES, anonymous
from loopwork.data.schema import DecisionExample, Question, stable_id

WORDS = (
    "alpha", "batch", "cursor", "delta", "entry", "frame", "group", "handle", "index", "joint", "kernel",
    "ledger", "marker", "node", "offset", "packet", "query", "record", "signal", "token", "unit", "vector",
    "window", "buffer", "chunk", "digest", "event", "field", "item", "label", "mapping", "option", "payload",
    "result", "source", "target", "value", "weight", "worker", "anchor", "bucket", "channel", "detail",
)  # fmt: skip


def _strip_docstring(fn: ast.AST) -> None:
    for node in ast.walk(fn):
        body = getattr(node, "body", None)
        if (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Module)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]


def _strip_annotations(fn: ast.AST) -> None:
    """Type annotations are not structure (and must not shift the name numbering)."""
    for node in ast.walk(fn):
        if isinstance(node, ast.arg):
            node.annotation = None
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            node.returns = None
        elif isinstance(node, ast.AnnAssign):
            node.annotation = ast.Name("_", ast.Load())


class _Rename(ast.NodeTransformer):
    def __init__(self, new: dict[str, str]) -> None:
        self.new = new

    def _n(self, name: str) -> str:
        return self.new.get(name, name)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._n(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._n(node.arg)
        node.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.name = self._n(node.name)
        node.returns = None
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.name = self._n(node.name)
        return node


def _identifiers(tree: ast.AST) -> list[str]:
    """Renamable identifiers in a deterministic (walk) order, first appearance only.

    Variables, parameters and function/class names. Attribute and keyword-argument names belong to
    other objects' interfaces, so they are kept (and compared) as written.
    """
    seen: dict[str, None] = {}
    for node in ast.walk(tree):
        for name in (
            node.id if isinstance(node, ast.Name) else None,
            node.arg if isinstance(node, ast.arg) else None,
            node.name if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) else None,
        ):
            if isinstance(name, str) and name not in KEEP_NAMES:
                seen.setdefault(name)
    return list(seen)


class _Literals(ast.NodeTransformer):
    def __init__(self, fn) -> None:
        self.fn = fn

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return ast.copy_location(ast.Constant(self.fn(node.value)), node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        return ast.copy_location(ast.Constant(self.fn("")), node)


def canonical(fn: ast.AST) -> str:
    tree = copy.deepcopy(fn)
    _strip_docstring(tree)
    _strip_annotations(tree)
    tree = _Rename({n: f"_{i}" for i, n in enumerate(_identifiers(tree))}).visit(tree)
    tree = _Literals(lambda v: type(v).__name__).visit(tree)
    return ast.dump(tree, annotate_fields=False, include_attributes=False)


def disguise(fn: ast.AST, rng: random.Random) -> ast.AST:
    """Same structure, new surface: fresh names and literal values, no docstring."""
    tree = copy.deepcopy(fn)
    _strip_docstring(tree)
    _strip_annotations(tree)
    old = _identifiers(tree)
    pool = [w for w in WORDS if w not in old and w not in KEEP_NAMES]
    rng.shuffle(pool)
    new: dict[str, str] = {}
    for i, name in enumerate(old):
        base = pool[i % len(pool)] if pool else "name"
        new[name] = base if i < len(pool) else f"{base}_{i}"
    tree = _Rename(new).visit(tree)

    def lit(v: object) -> object:
        if isinstance(v, bool) or v is None or v is Ellipsis:
            return v
        if isinstance(v, int):
            return rng.randint(0, 99)
        if isinstance(v, float):
            return round(rng.uniform(0, 10), 2)
        if isinstance(v, str):
            return rng.choice(WORDS) if v else ""
        if isinstance(v, bytes):
            return rng.choice(WORDS).encode()
        return v

    return ast.fix_missing_locations(_Literals(lit).visit(tree))


_CMP_FLIP = {ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
             ast.In: ast.NotIn, ast.NotIn: ast.In, ast.Is: ast.IsNot, ast.IsNot: ast.Is}  # fmt: skip


def mutate(fn: ast.AST, rng: random.Random) -> ast.AST | None:
    """One structural edit, or None if the function offers no site for it."""
    tree = copy.deepcopy(fn)
    sites: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            sites.append(("cmp", node))
        elif isinstance(node, ast.BoolOp):
            sites.append(("bool", node))
        elif isinstance(node, ast.If) and node.orelse:
            sites.append(("swap_if", node))
        elif isinstance(node, ast.Call) and node.args:
            sites.append(("drop_arg", node))
        body = getattr(node, "body", None)
        if isinstance(body, list) and len(body) >= 2 and not isinstance(node, ast.Module):
            sites.append(("del_stmt", node))
            sites.append(("swap_stmt", node))
    if not sites:
        return None
    kind, node = rng.choice(sites)
    if kind == "cmp" and isinstance(node, ast.Compare):
        node.ops[0] = _CMP_FLIP.get(type(node.ops[0]), ast.Eq)()
    elif kind == "bool" and isinstance(node, ast.BoolOp):
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif kind == "swap_if" and isinstance(node, ast.If):
        node.body, node.orelse = node.orelse, node.body
    elif kind == "drop_arg" and isinstance(node, ast.Call):
        node.args.pop(rng.randrange(len(node.args)))
    else:
        body = node.body  # ty: ignore[missing-attribute]
        i = rng.randrange(len(body) - 1)
        if kind == "del_stmt":
            body.pop(i + 1)
        else:
            body[i], body[i + 1] = body[i + 1], body[i]
    return ast.fix_missing_locations(tree)


def parse_function(src: str) -> ast.AST | None:
    try:
        mod = ast.parse(textwrap.dedent(src))
    except SyntaxError:
        return None
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef | ast.AsyncFunctionDef):
        return None
    return mod.body[0]


def task_clone(rng: random.Random, difficulty: int, src: str) -> Question | None:
    fn = parse_function(src)
    if fn is None:
        return None
    other = disguise(fn, rng)
    if rng.random() < 0.5:
        edited = mutate(other, rng)
        if edited is None:
            return None
        other = edited
    same = canonical(fn) == canonical(other)
    b = ast.unparse(other)
    instr = (
        "Ignoring the names of variables, parameters and functions, literal values, comments, docstrings, "
        "annotations and formatting, do functions A and B have the same structure?"
    )
    q = Question("same_structure", "noul", f"{instr}\n\nFUNCTION B:\n{b}", float(same), target=float(same))
    return q


def task_alpha(rng: random.Random, difficulty: int, target: str, others: Sequence[str]) -> tuple[str, Question] | None:
    fn = parse_function(target)
    if fn is None:
        return None
    key = canonical(fn)
    distract: list[str] = []
    for src in others:
        o = parse_function(src)
        if o is not None and canonical(o) != key and src not in distract:
            distract.append(src)
        if len(distract) == 3:
            break
    if len(distract) < 3:
        return None
    cands = [target, *distract]
    rng.shuffle(cands)
    keys = [f"fn_{i}" for i in range(4)]
    blocks = "\n\n".join(f"--- {k} ---\n{textwrap.dedent(c).rstrip()}" for k, c in zip(keys, cands, strict=True))
    state = f"ANONYMISED CODE:\n{anonymous(textwrap.dedent(target)).rstrip()}\n\nCANDIDATES:\n{blocks}"
    opts = {k: f"It is {k}." for k in keys}
    q = Question(
        "which",
        "choice",
        "Which candidate is the anonymised code, before names and literals were hidden?",
        keys[cands.index(target)],
        opts,
    )
    return state, q


@functools.cache
def stdlib_functions() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """(file, function sources of 5..30 lines) from the standard-library corpus."""
    from loopwork.data.selfsup import corpus

    out = []
    for path, lines in corpus():
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            continue
        fns = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
                end = node.end_lineno or node.lineno
                if 5 <= end - start <= 30:
                    fns.append("\n".join(lines[start:end]))
        if len(fns) >= 4:
            out.append((path, tuple(fns)))
    return tuple(out)


def make(
    rng: random.Random,
    difficulty: int,
    path: str,
    fns: Sequence[str],
    *,
    family: str,
    prefix: str,
    group: str,
    meta: dict,
) -> list[DecisionExample]:
    budget = (12, 16, 20, 25, 30)[difficulty - 1]  # longer functions at higher difficulty
    pool = [f for f in fns if f.count("\n") + 1 <= budget] or list(fns)
    if rng.random() < 0.5:
        src = rng.choice(pool)
        q = task_clone(rng, difficulty, src)
        if q is None:
            return []
        state = f"FUNCTION A ({path}):\n{textwrap.dedent(src).rstrip()}"
        task = f"{prefix}.clone"
    else:
        target = rng.choice(pool)
        others = [f for f in pool if f != target]
        rng.shuffle(others)
        res = task_alpha(rng, difficulty, target, others)
        if res is None:
            return []
        state, q = res
        task = f"{prefix}.alpha"
    return [
        DecisionExample(
            stable_id(group, task, q.instructions[-200:]), family, task, state, (q,), difficulty, group, dict(meta)
        )
    ]


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    files = stdlib_functions()
    if not files:
        return []
    path, fns = rng.choice(files)
    # same group as the `text` family's examples from this file, so a file is in one split everywhere
    return make(
        rng, difficulty, path, fns, family="struct", prefix="struct", group=stable_id("text", path), meta={"file": path}
    )
