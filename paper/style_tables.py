"""Add emphasis to the generated Typst tables: bold best values, accuracy shading, colored deltas.

aggregate.py writes plain tables from the run directories; this pass only restyles cells, it never
changes a number. It is idempotent: a styled file carries a marker and is skipped on later builds.

  best      per-column ("col") or per-row ("row") winner, by the first number in each cell, bolded
  heat      sequential single-hue shading on the first number, between lo and hi
  delta     cells that start with a sign are green when they improve and red when they worsen
  ours      rows whose label contains one of these strings get a tinted background and bold label
"""

from __future__ import annotations

import re
from pathlib import Path

MARK = "// styled: bold = best, shading = accuracy, green/red = better/worse"
NUM = re.compile(r"[-\u2212+]?\d+(?:\.\d+)?")
GOOD, BAD = "#047857", "#b91c1c"
OURS_FILL = "#e6f4f1"
HEAT_LO, HEAT_HI = (0xFF, 0xFF, 0xFF), (0x7F, 0xCF, 0xBF)  # white -> light teal; ink text stays legible

DEPTH = {"heat": (20, 95), "best": ("col", "max", [1, 2, 3, 4]), "ours": ["decision LoRA"]}
SCORERS = {"best": ("row", "max", [2, 3, 4, 5, 6]), "ours": ["LoRA+head", "Decision + head"]}
RULES: dict[str, dict] = {
    "e9_test_real.typ": DEPTH,
    "e9_test_synth.typ": DEPTH,
    "e9_test_hf.typ": DEPTH,
    "e9_local.typ": DEPTH,
    "e9_bench.typ": DEPTH,
    "e1_sweep.typ": {"heat": (0, 100), "best": ("row", "max", [1, 2, 3, 4, 5, 6])},
    "e0_loop.typ": {"heat": (30, 90), "best": ("col", "max", [2, 3, 4, 5, 6]), "ours": ["deep supervision"]},
    "e5_rl.typ": {"heat": (30, 90), "best": ("col", "max", [2, 3, 4, 5])},
    "e0_scale.typ": {"best": ("row", "max", [1, 2, 3, 4])},
    "e2_depth.typ": {"best": ("row", "min", [1, 2, 4]), "delta": ([3, 5], "lower")},
    "e9_wikitext.typ": {"best": ("col", "min", [1, 2, 3, 4])},
    "e4_clm.typ": {"heat": (0, 100), "heat_cols": [1, 2, 3, 4]},
    "e6_providers.typ": {"best": ("col", "max", [2])},
    "e7_providers.typ": {"best": ("col", "max", [2])},
    "e9_families.typ": {"best": ("row", "max", [2, 3, 4, 5, 6])},
    "e9_growing_state.typ": {"best": ("row", "max", [3, 4, 5, 6])},
    "e9_local_repo.typ": SCORERS,
    "e9_local_task.typ": SCORERS,
    "e9_tasks.typ": SCORERS,
    "e9_paired.typ": {"delta": ([5], "higher")},
    "order_eval.typ": {"delta": ([3], "higher"), "ours": ["Mean"]},
}


def split_cells(row: str) -> list[str]:
    """Split '[a], [b [c]], [d],' into cell bodies, respecting nested brackets."""
    cells, depth, cur = [], 0, ""
    for ch in row:
        if ch == "[":
            depth += 1
            if depth == 1:
                cur = ""
                continue
        elif ch == "]":
            depth -= 1
            if depth == 0:
                cells.append(cur)
                continue
        if depth >= 1:
            cur += ch
    return cells


def first_num(cell: str) -> float | None:
    m = NUM.search(cell.replace("*", ""))
    return float(m.group().replace("\u2212", "-")) if m else None


def heat(v: float, lo: float, hi: float) -> str:
    t = min(max((v - lo) / (hi - lo), 0.0), 1.0)
    rgb = (round(a + (b - a) * t) for a, b in zip(HEAT_LO, HEAT_HI, strict=True))
    return "#" + "".join(f"{c:02x}" for c in rgb)


def bold_first(cell: str) -> str:
    m = NUM.search(cell)
    return cell if not m or "*" in cell else f"{cell[: m.start()]}*{m.group()}*{cell[m.end() :]}"


def style_file(path: Path, rule: dict) -> bool:
    text = path.read_text()
    if MARK in text:
        return False
    lines = text.splitlines()
    hl = [i for i, ln in enumerate(lines) if "table.hline(" in ln]
    rows = [i for i in range(hl[1] + 1, hl[-1]) if lines[i].strip().startswith("[")]
    grid = [split_cells(lines[i]) for i in rows]
    bold = [[False] * len(r) for r in grid]

    if "best" in rule:
        axis, sense, cols = rule["best"]
        pick = max if sense == "max" else min
        groups = (
            [[(r, c) for r in range(len(grid))] for c in cols]
            if axis == "col"
            else [[(r, c) for c in cols] for r in range(len(grid))]
        )
        for g in groups:
            vals = {(r, c): first_num(grid[r][c]) for r, c in g if c < len(grid[r])}
            vals = {k: v for k, v in vals.items() if v is not None}
            if len(vals) > 1:
                top = pick(vals.values())
                for r, c in (k for k, v in vals.items() if v == top):
                    bold[r][c] = True

    heat_cols = rule.get("heat_cols", rule["best"][2] if "best" in rule else range(1, 99))
    out_rows = []
    for r, cells in enumerate(grid):
        ours = any(s in cells[0] for s in rule.get("ours", []))
        new = []
        for c, cell in enumerate(cells):
            body = bold_first(cell) if bold[r][c] else cell
            fill = None
            if "delta" in rule and c in rule["delta"][0]:
                s = cell.lstrip("[").strip()
                if s[:1] in "+-\u2212" and len(s) > 1 and s[1].isdigit():
                    better = (s[0] == "+") == (rule["delta"][1] == "higher")
                    body = f'#text(fill: rgb("{GOOD if better else BAD}"), weight: "bold")[{cell}]'
            if "heat" in rule and c in heat_cols and (v := first_num(cell)) is not None:
                fill = heat(v, *rule["heat"])
            if c == 0 and ours:
                body = f"*{body}*" if "*" not in body else body
            if ours and fill is None:
                fill = OURS_FILL
            new.append(f'table.cell(fill: rgb("{fill}"))[{body}]' if fill else f"[{body}]")
        indent = lines[rows[r]][: len(lines[rows[r]]) - len(lines[rows[r]].lstrip())]
        out_rows.append(indent + ", ".join(new) + ",")
    for i, row in zip(rows, out_rows, strict=True):
        lines[i] = row
    note = []
    if "best" in rule:
        note.append("Bold: best in each " + ("column" if rule["best"][0] == "col" else "row"))
    if "heat" in rule:
        note.append("darker shading means higher accuracy")
    if "delta" in rule:
        note.append("green improves, red worsens")
    body = "\n".join(lines)
    if note:
        body = re.sub(
            r"(caption: \[.*?)(\],\s*\)\s*<)",
            lambda m: f"{m.group(1)} {'; '.join(note).capitalize()}.{m.group(2)}",
            body,
            count=1,
            flags=re.S,
        )
    path.write_text(MARK + "\n" + body + "\n")
    return True


def style_all(tables: Path) -> list[str]:
    return [name for name, rule in RULES.items() if (tables / name).exists() and style_file(tables / name, rule)]


if __name__ == "__main__":
    print(style_all(Path(__file__).resolve().parent / "tables"))
