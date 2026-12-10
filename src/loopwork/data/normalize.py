"""Views of source code that drop what changes all the time and keep what carries structure.

Code has two kinds of content. Structure (control flow, calls, raises, imports, names that are
referenced elsewhere, short key-like strings such as config keys and event names) is what you search
by and what stays stable across versions. Volatile content (comments, license headers, timestamps,
build ids, hashes, version strings, free-text messages, large magic numbers) is close to random from
the model's point of view and drifts constantly. Training on it teaches noise.

- `volatile(src)`   drop comments; replace prose strings with `<str>`, ids/hashes with `<id>`, dates
                    with `<date>`, versions with `<ver>`, URLs/emails with `<url>`, numbers >= 1000
                    with `<num>`. Keeps names, docstrings, small numbers and identifier-like strings.
- `anonymous(src)`  structure only: also every literal masked, docstrings dropped and every
                    non-builtin variable/function/class name consistently renamed (`f1` functions,
                    `C1` classes, `v1` the rest). Attribute names are other objects' interfaces: kept.
- `skeleton(src)`   keep def/class headers, control-flow headers, raise/return/imports, calls and
                    assignments that call or look something up; elide pure local computation and
                    logging as `...`. A file preview for search, like jevgrep's file step.

The same view must be applied at training and at inference time (it is input preprocessing).
"""

from __future__ import annotations

import ast
import builtins
import io
import keyword
import re
import sys
import tokenize
from collections.abc import Callable

KEEP_NAMES = (
    set(keyword.kwlist) | set(keyword.softkwlist) | set(dir(builtins)) | set(sys.stdlib_module_names) | {"self", "cls"}
)
_KEY_LIKE = re.compile(r"[A-Za-z_][\w.:/-]{0,39}")
_VOLATILE = (
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I), "<id>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?\S*"), "<date>"),
    (re.compile(r"v?\d+\.\d+\.\d+\S*"), "<ver>"),
    (re.compile(r"(https?://|www\.)\S+|\S+@\S+\.\w+"), "<url>"),
    (re.compile(r"(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,}", re.I), "<id>"),
)


def _volatile_string(text: str) -> str | None:
    """Replacement for a string literal token, or None to keep it."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return "<str>"
    if isinstance(value, bytes):
        value = value.decode("latin-1")
    if not isinstance(value, str):
        return None
    for pattern, rep in _VOLATILE:
        if pattern.fullmatch(value):
            return rep
    if value == "" or _KEY_LIKE.fullmatch(value):
        return None  # keys, event names, modes ("w"), attribute names: structural
    return "<str>"


def _volatile_number(text: str) -> str | None:
    try:
        value = ast.literal_eval(text.replace("_", ""))
    except (ValueError, SyntaxError):
        return "<num>"
    return "<num>" if isinstance(value, int | float) and abs(value) >= 1000 else None


def _docstring_starts(src: str) -> set[tuple[int, int]]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                out.add((first.lineno, first.col_offset))
    return out


def _rewrite(
    src: str,
    *,
    comments: bool,
    strings: Callable[[str], str | None] | None,
    numbers: Callable[[str], str | None] | None,
    names: dict[str, str] | None = None,
    drop_docstrings: bool = False,
) -> str:
    lines = src.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    def off(pos: tuple[int, int]) -> int:
        return starts[pos[0] - 1] + pos[1]

    docs = _docstring_starts(src)
    edits: list[tuple[int, int, str]] = []
    fdepth, fstart = 0, (0, 0)
    after_dot = False
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.FSTRING_START:
                if fdepth == 0:
                    fstart = tok.start
                fdepth += 1
                continue
            if tok.type == tokenize.FSTRING_END:
                fdepth -= 1
                if fdepth == 0 and strings is not None:
                    edits.append((off(fstart), off(tok.end), "<str>"))
                continue
            if fdepth:
                continue
            if tok.type == tokenize.COMMENT and comments:
                edits.append((off(tok.start), off(tok.end), ""))
            elif tok.type == tokenize.STRING:
                if tok.start in docs:
                    if drop_docstrings:
                        edits.append((off(tok.start), off(tok.end), "..."))
                elif strings is not None and (rep := strings(tok.string)) is not None:
                    edits.append((off(tok.start), off(tok.end), rep))
            elif tok.type == tokenize.NUMBER and numbers is not None and (rep := numbers(tok.string)) is not None:
                edits.append((off(tok.start), off(tok.end), rep))
            elif tok.type == tokenize.NAME and names is not None and tok.string in names and not after_dot:
                edits.append((off(tok.start), off(tok.end), names[tok.string]))  # attributes keep their names
            after_dot = tok.type == tokenize.OP and tok.string == "."
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src  # not tokenizable: leave as is rather than corrupt it
    out = src
    for a, b, rep in sorted(edits, reverse=True):
        out = out[:a] + rep + out[b:]
    cleaned: list[str] = []
    for raw in out.splitlines():
        ln = raw.rstrip()
        if ln or (cleaned and cleaned[-1]):
            cleaned.append(ln)  # at most one blank line in a row (removed comments leave blanks)
    return "\n".join(cleaned).strip("\n") + "\n"


def volatile(src: str) -> str:
    return _rewrite(src, comments=True, strings=_volatile_string, numbers=_volatile_number)


def rename_map(src: str) -> dict[str, str]:
    """Consistent placeholder names, numbered in order of first appearance."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {}
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)}
    classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    mapping: dict[str, str] = {}
    counts = {"f": 0, "C": 0, "v": 0}
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return {}
    after_dot = False
    for tok in toks:
        if tok.type == tokenize.NAME and tok.string not in KEEP_NAMES and tok.string not in mapping and not after_dot:
            kind = "f" if tok.string in funcs else "C" if tok.string in classes else "v"
            counts[kind] += 1
            mapping[tok.string] = f"{kind}{counts[kind]}"
        after_dot = tok.type == tokenize.OP and tok.string == "."
    return mapping


def anonymous(src: str) -> str:
    return _rewrite(
        src,
        comments=True,
        strings=lambda s: "<str>",
        numbers=lambda s: "<num>",
        names=rename_map(src),
        drop_docstrings=True,
    )


_LOG_ROOTS = {"logger", "log", "logging", "print", "_log", "LOG"}


def _call_root(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute | ast.Call):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def skeleton(src: str, *, max_doc_lines: int = 3) -> str:
    """Structure lines only; elided runs become one `...` at their indentation."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    lines = src.splitlines()
    keep: set[int] = set()  # 0-based line indexes

    def span(a: int, b: int) -> None:
        keep.update(range(a - 1, b))

    def header(node: ast.stmt, body: list[ast.stmt]) -> None:
        span(node.lineno, max(node.lineno, body[0].lineno - 1))

    def clause_line(first_child: ast.stmt, lo: int, words: tuple[str, ...]) -> None:
        for idx in range(first_child.lineno - 1, lo - 1, -1):
            if lines[idx].strip().startswith(words):
                keep.add(idx)
                return

    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt):
            continue
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            span(start, max(node.lineno, node.body[0].lineno - 1))
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                end = first.end_lineno or first.lineno
                if end - first.lineno + 1 <= max_doc_lines:
                    span(first.lineno, end)
        elif isinstance(node, ast.If | ast.For | ast.AsyncFor | ast.While | ast.With | ast.AsyncWith):
            header(node, node.body)
            orelse = getattr(node, "orelse", [])
            if orelse and not (isinstance(node, ast.If) and isinstance(orelse[0], ast.If) and len(orelse) == 1):
                clause_line(orelse[0], node.body[-1].end_lineno or node.lineno, ("else",))
        elif isinstance(node, ast.Try | ast.TryStar):
            header(node, node.body)
            for h in node.handlers:
                span(h.lineno, max(h.lineno, h.body[0].lineno - 1))
            if node.orelse:
                clause_line(node.orelse[0], node.lineno, ("else",))
            if node.finalbody:
                clause_line(node.finalbody[0], node.lineno, ("finally",))
        elif isinstance(node, ast.Match):
            span(node.lineno, node.lineno)
            for case in node.cases:
                span(case.pattern.lineno, max(case.pattern.lineno, case.body[0].lineno - 1))
        elif isinstance(node, ast.Raise | ast.Return | ast.Import | ast.ImportFrom | ast.Global | ast.Nonlocal):
            span(node.lineno, node.end_lineno or node.lineno)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call | ast.Await | ast.Yield | ast.YieldFrom):
            if _call_root(node.value) not in _LOG_ROOTS:
                span(node.lineno, node.end_lineno or node.lineno)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            value = node.value
            module_level = node.col_offset == 0
            if module_level or isinstance(value, ast.Call | ast.Subscript | ast.Await):
                span(node.lineno, node.end_lineno or node.lineno)

    out: list[str] = []
    i = 0
    while i < len(lines):
        if i in keep and (not lines[i].strip() or lines[i].strip().startswith("#")):
            i += 1  # comments and blanks inside a kept header span carry no structure
            continue
        if i in keep:
            if (
                lines[i].startswith(("def ", "async def ", "class ", "@"))
                and out
                and out[-1]
                and not out[-1].startswith("@")
            ):
                out.append("")  # a blank line before each top-level definition, for readability
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and j not in keep:
            j += 1
        code = [ln for ln in lines[i:j] if ln.strip() and not ln.strip().startswith("#")]
        if code:
            indent = code[0][: len(code[0]) - len(code[0].lstrip())]
            out.append(f"{indent}...")
        i = j
    return "\n".join(out) + "\n"


def preview(src: str) -> str:
    """Skeleton, then volatile content removed: the file view used by search tasks."""
    return volatile(skeleton(src))
