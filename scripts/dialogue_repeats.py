"""Run the two additional paired training seeds on the existing Halo 1.3.0 Modal setup."""

from pathlib import Path

import modal

from loopwork.jobs import gpu_app, halo_1gpu_train

ROOT = Path(__file__).resolve().parents[1]


def recipe(arm: str, seed: int) -> tuple[str, tuple[str, ...], str]:
    if arm not in ("fixed", "sampled", "elastic") or seed not in (43, 44):
        raise ValueError((arm, seed))
    name = f"e2-repeat-{arm}-{seed}"
    config = "control-fixedk3" if arm == "fixed" else "elastic-lora"
    text = (ROOT / f"configs/inkling2-mini-{config}.yaml").read_text()
    extra = (
        "--max_steps=300",
        f"--seed={seed}",
        f"--elastic_seed={seed - 42}",
        f"--output_dir=/mnt/halo/checkpoints/{name}",
    )
    if arm == "sampled":
        extra += ("--elastic_distill_alpha=0.0",)
    return text, extra, name


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=("fixed", "sampled", "elastic"))
    args = parser.parse_args()
    with modal.enable_output(), gpu_app.run(detach=True):
        for seed in (43, 44):
            for arm in args.arms:
                config, overrides, run = recipe(arm, seed)
                call = halo_1gpu_train.spawn("elastic-sft", config, overrides, run)
                print(run, call.object_id, flush=True)
