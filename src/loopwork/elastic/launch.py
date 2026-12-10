"""Halo SFT with Loopwork's elastic loop-depth trainer, on the unmodified public Halo image.

No Halo file is edited and nothing is installed. `main`:
  1. moves the `elastic_*` keys out of the YAML config (Halo's parser refuses unknown keys) into an
     `ElasticLoopConfig`, and writes the rest to a temporary YAML;
  2. loads Halo's own `scripts/training/sft.py` as a module and replaces its `DistributedSFTTrainer`
     name with `DistributedElasticLoopTrainer`, a subclass built at runtime (`halo_patch`);
  3. runs that script's `main()` exactly as `halo launch sft` would.

Entry points: `experiments/loopwork/scripts/elastic_sft.py` in the Halo fork, or `python -m loopwork.elastic.launch`.
`--key=value` overrides after the config pass through to Halo; `--elastic_*=` overrides are applied here.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ELASTIC_FIELDS = {
    "elastic_passes": "passes",
    "elastic_weights": "weights",
    "elastic_teacher_passes": "teacher_passes",
    "elastic_step_mode": "step_mode",
    "elastic_disable_adapter_for_teacher": "disable_adapter_for_teacher",
    "elastic_distill_alpha": "distill_alpha",
    "elastic_temperature": "temperature",
    "elastic_loss_kind": "loss_kind",
    "elastic_jsd_beta": "jsd_beta",
    "elastic_divergence_chunk_tokens": "divergence_chunk_tokens",
    "elastic_seed": "seed",
}


def split_elastic(yaml_text: str, overrides: list[str]) -> tuple[dict[str, Any], str, list[str]]:
    """(ElasticLoopConfig kwargs, YAML text without elastic keys, overrides without elastic keys).

    Lines are dropped rather than the YAML re-dumped, so Halo reads the rest of the config byte for byte."""
    import yaml

    kept, elastic_lines = [], []
    for line in yaml_text.splitlines(keepends=True):
        key = line.split(":", 1)[0].strip()
        (elastic_lines if not line[:1].isspace() and key.startswith("elastic_") else kept).append(line)
    raw: dict[str, Any] = yaml.safe_load("".join(elastic_lines)) or {}
    rest = []
    for arg in overrides:
        key, sep, val = arg.removeprefix("--").partition("=")
        if sep and key.startswith("elastic_"):
            raw[key] = yaml.safe_load(val)
        else:
            rest.append(arg)
    unknown = sorted(k for k in raw if k not in ELASTIC_FIELDS)
    if unknown:
        raise SystemExit(f"unknown elastic keys: {unknown}")
    kwargs = {ELASTIC_FIELDS[k]: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    return kwargs, "".join(kept), rest


def find_sft_script() -> Path:
    """Halo's `scripts/training/sft.py`: $HALO_ROOT, the cwd, the fork the entry script sits in, then /workspace."""
    entry = Path(sys.argv[0]).resolve().parents if sys.argv and sys.argv[0] else ()
    roots = [os.environ.get("HALO_ROOT"), os.getcwd(), *map(str, entry), "/workspace"]
    for root in filter(None, roots):
        cand = Path(root) / "scripts" / "training" / "sft.py"
        if cand.is_file():
            return cand
    raise SystemExit("Halo's scripts/training/sft.py not found; run from the Halo fork root or set HALO_ROOT")


def main(argv: list[str]) -> None:
    if not argv or not argv[0].endswith((".yaml", ".yml")):
        raise SystemExit(__doc__)
    from loopwork.elastic.config import ElasticLoopConfig
    from loopwork.elastic.halo_patch import build_elastic_trainer_cls

    kwargs, halo_yaml, overrides = split_elastic(Path(argv[0]).read_text(), argv[1:])
    elastic = ElasticLoopConfig(**kwargs)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix="halo-sft-", delete=False) as f:
        f.write(halo_yaml)

    trainer_cls = build_elastic_trainer_cls(elastic)
    writer = _run_writer(elastic)
    if writer is not None:
        from loopwork.elastic.halo_patch import make_run_schema_callback

        callback = make_run_schema_callback(writer)
        base_cls = trainer_cls

        class _TrainerWithRunSchema(base_cls):  # type: ignore[valid-type, misc]
            def __init__(self, *args: Any, **kw: Any) -> None:
                super().__init__(*args, **kw)
                self.add_callback(callback)

        trainer_cls = _TrainerWithRunSchema

    sft_path = find_sft_script()
    spec = importlib.util.spec_from_file_location("halo_sft_script", sft_path)
    assert spec is not None and spec.loader is not None
    sft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sft)
    vars(sft)["DistributedSFTTrainer"] = trainer_cls
    print(f"[loopwork] {sft_path} with DistributedElasticLoopTrainer, {elastic}", flush=True)

    sys.argv = [str(sft_path), f.name, *overrides]
    try:
        sft.with_distributed_teardown(sft.main)()
    except BaseException:
        if writer is not None:
            writer.finish("failed")
        raise
    if writer is not None:
        writer.finish("done")


def _run_writer(elastic: Any) -> Any:
    """A `runs/<run_id>` writer on global rank 0 when `LOOPWORK_OUT` and `LOOPWORK_RUN_NAME` are set (Modal jobs)."""
    from dataclasses import asdict

    out, name = os.environ.get("LOOPWORK_OUT"), os.environ.get("LOOPWORK_RUN_NAME")
    if not out or not name or os.environ.get("RANK", "0") != "0":
        return None
    from loopwork.hosts import detect_host
    from loopwork.schema import RunMeta, RunWriter, new_run_id

    is_control = elastic.distill_alpha == 0.0 and tuple(elastic.passes) == (elastic.teacher_passes,)
    meta = RunMeta(
        run_id=new_run_id(name),
        experiment="E2",
        kind="train",
        host=detect_host(),
        config={"elastic": asdict(elastic)},
        tags=["e2", "inkling", f"control:fixed-k{elastic.teacher_passes}" if is_control else "elastic"],
        notes="Halo SFT with Loopwork's elastic trainer; eval sweeps held-out sft_loss@k for k=1..4.",
    )
    return RunWriter(out, meta)


if __name__ == "__main__":
    main(sys.argv[1:])
