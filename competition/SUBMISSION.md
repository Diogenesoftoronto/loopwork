# Loopwork · Looping, Fast and Slow

**Track** `ft-inkling` · **Model** `thinkingmachines/Inkling-2-Mini` · **Best-use tracks** Modal and Baseten

Team lead: @Diogenesoftoronto

Branch of the public fork that holds the final code: `work`

## What changed and why

Inkling normally makes three passes through its shared block. Changing this count can sharply reduce accuracy. A runtime subclass of Halo’s SFT trainer samples one to four passes per micro-batch and trains a rank-16 attention adapter on UltraChat. Disabling the adapter supplies a frozen three-pass teacher for reverse KL alongside response cross-entropy.

## Result

**50.52% base to 67.77% adapted** across equally weighted depths (+17.25 points). Each cell gives base → adapter accuracy (%) on the same 400 public-code questions. Each evaluation seed shuffled the options. The entry is the original seed-42 checkpoint.

| Passes | Seed 42 | Seed 43 | Seed 44 |
| --- | ---: | ---: | ---: |
| 1 | 29.25 → 48.50 | 33.25 → 50.00 | 29.25 → 53.25 |
| 2 | 46.00 → 67.50 | 46.00 → 69.25 | 46.25 → 69.00 |
| 3 (native) | 81.75 → 78.75 | 80.25 → 81.25 | 83.75 → 81.00 |
| 4 | 40.25 → 70.00 | 44.00 → 73.00 | 46.25 → 71.75 |

A matched fixed-depth adapter scored 51.42% overall and 83.67% at three passes. The [paper](https://research.notorganic.info/loopwork/paper.pdf) separates the teacher and depth effects across three training seeds and times local and remote H200 decisions.

## How to reproduce

On either checkout in Halo Hopper 1.3.0, the manifest verifies the portable scorer and runs both models.

```bash
python -c 'import hashlib,runpy,sys; from huggingface_hub import hf_hub_download; p=hf_hub_download("diogenesoftoronto/loopwork-code-eval","eval.pyz",repo_type="dataset"); hashlib.sha256(open(p,"rb").read()).hexdigest()=="de0835101b7603b37eb337c2d95263fcd7180c543e2a705f2d626bf377f071da" or sys.exit("Scorer checksum mismatch"); runpy.run_path(p,run_name="__main__")'
```

One H200 took 884.12 s with cached weights, bfloat16, a 2,048-token context cap and 24,576 tokens per batch at most. In the submission checkout, `python experiments/loopwork/scripts/eval_inkling.py` runs the same scorer from source.

## What it builds on

[Halo](https://github.com/whitecircle/halo), [Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and [LoRA](https://arxiv.org/abs/2106.09685). The paper lists the source repositories and supplementary benchmarks.

## Limits

Three passes remained best for both models (81.92% base, 80.33% adapted). Eight repositories limit generalization. The live Inkling tests cover short navigation tasks using position telemetry. Level completion and multiplayer demonstrations use separate controllers.

## Acknowledgment

- Rules read and accepted by: @Diogenesoftoronto, 2026-12-12
