#!/usr/bin/env python
"""Halo SFT with Loopwork's elastic loop-depth trainer, on the unmodified public Halo image.

No Halo file is edited and nothing is installed: this runs Halo's own `scripts/training/sft.py` with
its `DistributedSFTTrainer` swapped for Loopwork's runtime subclass (see `loopwork.elastic.launch`).

From the root of the Halo fork, inside the Halo 1.3.0 image:

    python experiments/loopwork/scripts/elastic_sft.py experiments/loopwork/configs/inkling2-mini-elastic-lora.yaml
    torchrun --nproc_per_node 4 experiments/loopwork/scripts/elastic_sft.py CONFIG.yaml --expert_parallel_size=4

`--key=value` overrides after the config pass through to Halo; `--elastic_*=` overrides are applied here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loopwork.elastic.launch import main

if __name__ == "__main__":
    main(sys.argv[1:])
