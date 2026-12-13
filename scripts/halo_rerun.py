"""Supplementary small-model rerun: `python experiments/loopwork/scripts/halo_rerun.py` from the root of the Halo fork.

Built for the Halo competition's rerun rules: a clean checkout on the public Halo 1.3.0 image, one NVIDIA
GPU, no tokens, nothing installed, a few minutes. It imports Loopwork straight from `src/` and uses only
packages the Halo image already ships (torch, numpy, typer, rich). No network access, no API calls: the
provider benchmarks (E6/E7) need credentials and are rerun separately with `loopwork reproduce`.

It runs the quick scale of the GPU experiments (E0 looped-transformer suites, E3 sampler benchmark, E5
GRPO vs elastic self-distillation) and prints the E5 summary as JSON on the last line of stdout.
`--full` runs the paper scale instead (about 1.25 GPU-hours on one H100).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stages", default="e0,e3,e5", help="comma list of e0,e3,e5")
    ap.add_argument("--full", action="store_true", help="paper scale instead of the quick rerun")
    ap.add_argument("--out", type=Path, default=ROOT / "runs-rerun")
    args = ap.parse_args()

    from loopwork.reproduce import GPU_STAGES, Scale, parse_stages, run_gpu_stages

    stages = [s for s in parse_stages(args.stages) if s in GPU_STAGES]
    os.environ.setdefault("LOOPWORK_OUT", str(args.out))
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = run_gpu_stages(stages, args.out, Scale() if args.full else Scale.quick())
    summary = {"scale": "full" if args.full else "quick", "elapsed_s": round(time.time() - t0, 1), **results}
    (args.out / "rerun_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
