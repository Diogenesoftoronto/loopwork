"""The run-data contract (docs/RUN_SCHEMA.md) as code.

Every producer (local lab, Modal jobs, eval scripts) writes through `RunWriter`; every consumer
(dashboard, marimo notebooks, writeup figures) reads through `load_run` / `iter_runs`. Stdlib only,
because this module is imported inside the Halo image on Modal too.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

Kind = Literal["train", "eval", "probe"]
Status = Literal["running", "done", "failed"]
Experiment = Literal["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "smoke"]


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(name: str, *, now: datetime | None = None) -> str:
    """`<yyyymmdd-hhmm>-<name>`, UTC."""
    return f"{(now or datetime.now(UTC)).strftime('%Y%m%d-%H%M')}-{name}"


@dataclass(slots=True)
class RunMeta:
    run_id: str
    experiment: Experiment
    kind: Kind
    host: str
    config: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)  # controls MUST carry a "control:<name>" tag
    status: Status = "running"
    started: str = field(default_factory=utc_now)
    ended: str | None = None
    gpu_hours: float = 0.0
    usd: float = 0.0
    notes: str = ""

    @property
    def controls(self) -> list[str]:
        return [t.removeprefix("control:") for t in self.tags if t.startswith("control:")]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Self:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass(slots=True, frozen=True)
class EvalRow:
    """One point of a swept evaluation, e.g. accuracy of one task at one loop count."""

    task: str
    metric: str
    value: float
    ci_lo: float
    ci_hi: float
    n: int
    passes: int | None = None
    layer_calls: int | None = None
    control: str | None = None  # e.g. "shuffled-key"; None for the treatment
    chance: float | None = None


@dataclass(slots=True, frozen=True)
class Probe:
    """A heatmap: z[i][j] is the value at (y[i], x[j])."""

    name: str
    x_label: str
    y_label: str
    x: list[Any]
    y: list[Any]
    z: list[list[float]]
    value_label: str


class RunWriter:
    """Append-only writer for one run directory. Use as a context manager so the run is marked
    done or failed (with cost) even when the job crashes."""

    def __init__(self, root: Path | str, meta: RunMeta, *, usd_per_hour: float = 0.0) -> None:
        self.meta = meta
        self.dir = Path(root) / meta.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self._usd_per_hour = usd_per_hour
        self._t0 = time.time()
        self._write_meta()

    # --- lifecycle -------------------------------------------------------------------------
    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.finish("failed" if exc_type else "done")

    def finish(self, status: Status = "done", *, gpu_hours: float | None = None, usd: float | None = None) -> None:
        """Mark the run finished. Cost defaults to wall-clock x price; pass explicit values for
        externally measured costs (e.g. a synced Modal bill)."""
        self.meta.status = status
        self.meta.ended = utc_now()
        self._update_cost()
        if gpu_hours is not None:
            self.meta.gpu_hours = gpu_hours
        if usd is not None:
            self.meta.usd = usd
        self._write_meta()

    # --- writers ---------------------------------------------------------------------------
    def log(self, step: int, *, t: float | None = None, **metrics: float) -> None:
        rec = {"step": step, "t": t if t is not None else time.time(), **{k: _finite(v) for k, v in metrics.items()}}
        with (self.dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")

    def eval(self, name: str, rows: list[EvalRow], *, x: str = "passes") -> Path:
        return self._json(f"evals/{name}.json", {"name": name, "x": x, "rows": [asdict(r) for r in rows]})

    def probe(self, probe: Probe) -> Path:
        return self._json(f"probes/{probe.name}.json", asdict(probe))

    def sample(self, step: int, prompt: str, target: str, outputs: Mapping[str, str]) -> None:
        with (self.dir / "samples.jsonl").open("a") as f:
            f.write(json.dumps({"step": step, "prompt": prompt, "target": target, "outputs": dict(outputs)}) + "\n")

    def artifact(self, rel: str, obj: Any) -> Path:
        """Free-form JSON next to the schema files (e.g. per-item correctness for paired tests)."""
        return self._json(rel, obj)

    # --- internals -------------------------------------------------------------------------
    def _update_cost(self) -> None:
        hours = (time.time() - self._t0) / 3600
        self.meta.gpu_hours = round(hours, 4)
        self.meta.usd = round(hours * self._usd_per_hour, 3)

    def _write_meta(self) -> None:
        self._json("meta.json", asdict(self.meta))

    def _json(self, rel: str, obj: Any) -> Path:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(_sanitize(obj), indent=1, allow_nan=False))
        tmp.replace(p)  # atomic: readers never see half a file
        return p


# --- readers ---------------------------------------------------------------------------------
@dataclass(slots=True)
class Run:
    meta: RunMeta
    dir: Path

    def metrics(self) -> list[dict[str, Any]]:
        return self.metrics_since(0)[0]

    def metrics_since(self, offset: int) -> tuple[list[dict[str, Any]], int]:
        """Records appended after byte `offset`, and the new offset. Stops at the last complete
        line, so a reader racing a writer never sees half a record."""
        return _read_jsonl_since(self.dir / "metrics.jsonl", offset)

    def samples_since(self, offset: int) -> tuple[list[dict[str, Any]], int]:
        return _read_jsonl_since(self.dir / "samples.jsonl", offset)

    def evals(self) -> dict[str, list[EvalRow]]:
        out: dict[str, list[EvalRow]] = {}
        for p in sorted((self.dir / "evals").glob("*.json")):
            d = json.loads(p.read_text())
            if isinstance(d, dict) and "rows" in d:
                out[d.get("name", p.stem)] = [EvalRow(**r) for r in d["rows"]]
        return out

    def probes(self) -> dict[str, Probe]:
        return {p.stem: Probe(**json.loads(p.read_text())) for p in sorted((self.dir / "probes").glob("*.json"))}

    def samples(self) -> list[dict[str, Any]]:
        return self.samples_since(0)[0]


def _finite(v: Any) -> Any:
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _sanitize(obj: Any) -> Any:
    """NaN/inf -> null so browsers' JSON.parse accepts every file we write."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize(v) for v in obj]
    return _finite(obj)


def _read_jsonl_since(p: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    if not p.exists():
        return [], offset
    with p.open("rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1  # only complete lines
    recs = [json.loads(line) for line in data[:end].splitlines() if line.strip()]
    return recs, offset + end


def load_run(path: Path | str) -> Run:
    d = Path(path)
    return Run(RunMeta.from_dict(json.loads((d / "meta.json").read_text())), d)


def iter_runs(root: Path | str = "runs", *, include_demo: bool = False) -> Iterator[Run]:
    for d in sorted(Path(root).iterdir()) if Path(root).exists() else []:
        if (d / "meta.json").exists() and (include_demo or not d.name.startswith("_demo")):
            yield load_run(d)
