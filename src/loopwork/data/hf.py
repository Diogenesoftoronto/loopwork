"""Real datasets from the Hugging Face Hub with answers known for sure (labels from the dataset).

`loopwork data fetch-hf` streams a capped, shuffled sample of each source into `data/hf/` (gitignored)
as ready-to-use records; the `hf` family then samples from them. Each record keeps the source split,
so official test/validation splits stay held out, and held-out-only sources never enter training.

| source            | dataset                          | licence     | role                        |
|-------------------|----------------------------------|-------------|-----------------------------|
| `gsm8k`           | openai/gsm8k (main)              | MIT         | train / test (official)     |
| `proofwriter`     | tasksource/proofwriter           | CC-BY (AI2) | train / test (official)     |
| `folio`           | tasksource/folio                 | CC-BY-SA    | train / validation -> test  |
| `arc`             | allenai/ai2_arc (ARC-Challenge)  | CC-BY-SA    | test only                   |
| `tabular:<name>`  | inria-soda/tabular-benchmark     | per dataset | whole datasets held out     |

Real labels have no exact probability, so these questions carry no `target`; proper-score training
on the realised label is still calibrated in expectation. ProofWriter's open-world "Unknown" and
FOLIO's "Uncertain" answers train abstention on real data.
"""

from __future__ import annotations

import functools
import json
import os
import random
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from loopwork.data.schema import DecisionExample, Question, stable_id


def hf_dir() -> Path:
    return Path(os.environ.get("LOOPWORK_HF_DIR", "data/hf"))


def _num(s: str) -> int | None:
    try:
        v = float(s.replace(",", "").strip())
    except ValueError:
        return None
    return int(v) if v == int(v) else None


def conv_gsm8k(row: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    ans = _num(row["answer"].rsplit("####", 1)[-1])
    if ans is None:
        return None
    nums = [n for n in (_num(x) for x in re.findall(r"\d[\d,]*", row["question"])) if n is not None]
    wrong = [ans + 1, ans - 1, ans * 2, ans // 2 if ans > 1 else ans + 2, ans + 10, *(n for n in nums if n != ans)]
    vals = list(dict.fromkeys(v for v in wrong if v != ans))
    rng.shuffle(vals)
    opts = [ans, *vals[:3]]
    rng.shuffle(opts)
    keys = [f"v{i}" for i in range(len(opts))]
    return {
        "task": "hf.gsm8k",
        "state": row["question"],
        "q": "What is the answer?",
        "options": {k: str(v) for k, v in zip(keys, opts, strict=True)},
        "answer": keys[opts.index(ans)],
        "difficulty": min(5, 1 + row["answer"].count("\n") // 2),
    }


def conv_proofwriter(row: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    open_world = "-OWA-" in str(row.get("id", ""))
    opts = {"true": "True: it follows from the facts and rules.", "false": "False: its negation follows."}
    if open_world:
        opts["unknown"] = "Unknown: neither it nor its negation follows."
    ans = str(row["answer"]).strip().lower()
    if ans not in opts:
        return None
    world = "open-world (unstated facts are unknown)" if open_world else "closed-world (unstated facts are false)"
    return {
        "task": "hf.proofwriter",
        "state": f"THEORY ({world}):\n{row['theory']}",
        "q": f'Is the statement "{row["question"]}" true, false{", or unknown" if open_world else ""}?',
        "options": opts,
        "answer": ans,
        "difficulty": min(5, 1 + int(row.get("QDep") or 0)),
    }


def conv_folio(row: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    ans = str(row["label"]).strip().lower()
    opts = {"true": "True", "false": "False", "uncertain": "Uncertain: the premises do not settle it."}
    if ans not in opts:
        return None
    return {
        "task": "hf.folio",
        "state": f"PREMISES:\n{row['premises']}",
        "q": f'Given only the premises, is this conclusion true, false or uncertain? "{row["conclusion"]}"',
        "options": opts,
        "answer": ans,
        "difficulty": 4,
    }


def conv_arc(row: dict[str, Any], rng: random.Random) -> dict[str, Any] | None:
    labels, texts = row["choices"]["label"], row["choices"]["text"]
    if row["answerKey"] not in labels:
        return None
    return {
        "task": "hf.arc",
        "state": "SCIENCE QUESTION",
        "q": row["question"],
        "options": {f"opt_{lab}": t for lab, t in zip(labels, texts, strict=True)},
        "answer": f"opt_{row['answerKey']}",
        "difficulty": 3,
    }


# (name, dataset, config, {source split: our split}, cap per split, converter)
SOURCES: tuple[tuple[str, str, str | None, dict[str, str], int, Callable[..., dict[str, Any] | None]], ...] = (
    ("gsm8k", "openai/gsm8k", "main", {"train": "train", "test": "test"}, 8000, conv_gsm8k),
    ("proofwriter", "tasksource/proofwriter", None, {"train": "train", "test": "test"}, 20000, conv_proofwriter),
    ("folio", "tasksource/folio", None, {"train": "train", "validation": "test"}, 2000, conv_folio),
    ("arc", "allenai/ai2_arc", "ARC-Challenge", {"test": "test"}, 2000, conv_arc),
)
TABULAR = "inria-soda/tabular-benchmark"
TABULAR_MAX_COLS = 12
TABULAR_ROWS = 3000


def _stream(dataset: str, config: str | None, split: str, cap: int) -> Iterator[dict[str, Any]]:
    """A uniform random sample of `cap` rows (full download, then shuffle).

    Not a streaming shuffle buffer: several sources are sorted (by label, by proof depth), and a
    buffer only ever sees the start of the file.
    """
    from datasets import load_dataset

    ds = load_dataset(dataset, config, split=split)
    ds = ds.shuffle(seed=0).select(range(min(cap, len(ds))))
    yield from ds


def _n_columns(dataset: str, config: str) -> int:
    import urllib.parse
    import urllib.request

    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": "train"})
    with urllib.request.urlopen(f"https://datasets-server.huggingface.co/first-rows?{q}", timeout=60) as r:
        return len(json.load(r)["features"])


def fetch(names: set[str] | None = None) -> dict[str, int]:
    """Download and convert; returns records written per source/split."""
    out_dir = hf_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    for name, dataset, config, splits, cap, conv in SOURCES:
        if names and name not in names:
            continue
        rng = random.Random(f"hf:{name}")
        with (out_dir / f"{name}.jsonl").open("w") as fh:
            for src_split, our_split in splits.items():
                n = 0
                for row in _stream(dataset, config, src_split, cap):
                    rec = conv(row, rng)
                    if rec is not None:
                        fh.write(json.dumps({**rec, "split": our_split, "source": f"{dataset}:{src_split}"}) + "\n")
                        n += 1
                written[f"{name}:{our_split}"] = n
    if not names or "tabular" in names:
        written.update(fetch_tabular(out_dir / "tabular"))
    return written


def fetch_tabular(out_dir: Path) -> dict[str, int]:
    import urllib.request

    out_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://datasets-server.huggingface.co/splits?dataset={TABULAR}", timeout=60) as r:
        configs = sorted({s["config"] for s in json.load(r)["splits"] if s["config"].startswith("clf_")})
    eligible = []
    for cfg in configs:
        if _n_columns(TABULAR, cfg) > TABULAR_MAX_COLS + 1:
            continue  # wide tables do not fit a prompt; checked before downloading
        rows = list(_stream(TABULAR, cfg, "train", TABULAR_ROWS))
        if not rows:
            continue
        eligible.append(cfg)
        with (out_dir / f"{cfg}.jsonl").open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    write_tabular_splits(out_dir, eligible)
    return {f"tabular:{c}": TABULAR_ROWS for c in eligible}


def write_tabular_splits(out_dir: Path, configs: list[str]) -> dict[str, str]:
    """Every third underlying dataset is held out entirely (tests transfer to unseen real tables).

    The benchmark ships some datasets twice (`clf_cat_electricity` / `clf_num_electricity`), so the
    split is decided per underlying dataset and both encodings always land on the same side.
    """
    base = {c: c.split("_", 2)[-1] for c in configs}
    test = set(sorted(set(base.values()))[1::3])
    splits = {c: "test" if base[c] in test else "train" for c in configs}
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2))
    return splits


@functools.cache
def _records() -> dict[str, tuple[dict[str, Any], ...]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for name, *_ in SOURCES:
        path = hf_dir() / f"{name}.jsonl"
        if path.exists():
            for line in path.open():
                rec = json.loads(line)
                out[rec["split"]].append(rec)
    return {k: tuple(v) for k, v in out.items()}


@functools.cache
def _tables() -> dict[str, tuple[str, tuple[dict[str, Any], ...]]]:
    d = hf_dir() / "tabular"
    if not (d / "splits.json").exists():
        return {}
    splits = json.loads((d / "splits.json").read_text())
    return {cfg: (sp, tuple(json.loads(ln) for ln in (d / f"{cfg}.jsonl").open())) for cfg, sp in splits.items()}


def _fmt(v: object) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _table_example(rng: random.Random, difficulty: int, split: str) -> DecisionExample | None:
    tables = [(c, rows) for c, (sp, rows) in _tables().items() if sp == split]
    if not tables:
        return None
    cfg, rows = rng.choice(tables)
    cols = list(rows[0])
    label = cols[-1]
    classes = sorted({str(r[label]) for r in rows})
    if len(classes) > 6:
        return None
    n = (12, 20, 32, 40, 48)[difficulty - 1]
    sample = rng.sample(rows, n + 1)
    lines = [" | ".join(c.rstrip(":") for c in cols)]
    lines += [" | ".join(_fmt(r[c]) for c in cols) for r in sample[:-1]]
    q_row = sample[-1]
    lines.append(" | ".join([*(_fmt(q_row[c]) for c in cols[:-1]), "?"]))
    state = (
        f"TABLE ({cfg.split('_', 2)[-1]}): `{label.rstrip(':')}` is recorded for every row except the last.\n"
        + "\n".join(lines)
    )
    if len(state) > 6000:
        return None
    opts = {f"c_{i}": f"{label.rstrip(':')} = {c}" for i, c in enumerate(classes)}
    q = Question(
        "label",
        "choice",
        f"What is `{label.rstrip(':')}` for the last row?",
        f"c_{classes.index(str(q_row[label]))}",
        opts,
    )
    group = stable_id("hf-tab", cfg, json.dumps(q_row, sort_keys=True))
    return DecisionExample(
        stable_id(group, "t"), "hf", "hf.tabular", state, (q,), difficulty, group, {"dataset": cfg, "split": split}
    )


def make(rng: random.Random, difficulty: int, split: str) -> list[DecisionExample]:
    if rng.random() < 0.3:
        ex = _table_example(rng, difficulty, split)
        return [ex] if ex else []
    recs = _records().get(split, ())
    if not recs:
        return []
    rec = rng.choice(recs)
    keys = list(rec["options"])
    rng.shuffle(keys)
    q = Question("answer", "choice", rec["q"], rec["answer"], {k: rec["options"][k] for k in keys})
    group = stable_id("hf", rec["source"], rec["state"], rec["q"])
    meta = {"source": rec["source"], "split": split}
    return [
        DecisionExample(
            stable_id(group, "q"), "hf", rec["task"], rec["state"], (q,), int(rec["difficulty"]), group, meta
        )
    ]


def generate(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    """Mixed into training: only records from training splits (test splits via `generate_test`)."""
    return make(rng, difficulty, "train")


def generate_test(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    return make(rng, difficulty, "test")
