"""The eval stack against the real looped architecture (transformers' Inkling2Loop), at toy size.

Checks the assumptions E1 rests on: the pass-count knob actually changes the forward, right
padding is exact (so batches need no attention mask), and a full sweep writes valid run files.
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from loopwork.evals import scoring  # noqa: E402
from loopwork.evals.loop_sweep import SweepConfig, run_sweep  # noqa: E402
from loopwork.evals.tiny import VOCAB, CharTokenizer  # noqa: E402
from loopwork.evals.tiny import tiny_mini as make_tiny  # noqa: E402
from loopwork.schema import RunMeta, RunWriter, load_run  # noqa: E402

V = VOCAB


@pytest.fixture(scope="module")
def tiny_mini():
    return make_tiny()


def test_pass_knob_changes_forward(tiny_mini) -> None:
    x = torch.randint(1, V, (2, 16))
    outs = {}
    for k in (1, 3):
        assert scoring.set_loop_passes(tiny_mini, k) >= 1
        with torch.no_grad():
            outs[k] = tiny_mini(input_ids=x).logits
    scoring.set_loop_passes(tiny_mini, 3)
    assert (outs[1] - outs[3]).abs().max() > 1e-4


def test_right_padding_is_exact(tiny_mini) -> None:
    x = torch.randint(1, V, (1, 24))
    with torch.no_grad():
        short = tiny_mini(input_ids=x[:, :10]).logits
        long = tiny_mini(input_ids=x).logits[:, :10]
    assert (short - long).abs().max() < 1e-5


def test_sweep_end_to_end(tiny_mini, tmp_path) -> None:
    cfg = SweepConfig(passes=(1, 2, 3), n_per_task=16, tasks=("add_2d", "mul_2dx1d"), nll_chunks=4, nll_chunk_len=32)
    with RunWriter(tmp_path, RunMeta("tiny", "smoke", "eval", "test")) as w:
        run_sweep(tiny_mini, CharTokenizer(), cfg, w, text_chunks=torch.randint(1, V, (4, 32)))
    run = load_run(tmp_path / "tiny")
    sweep = run.evals()["loop_sweep"]
    assert {r.passes for r in sweep} == {1, 2, 3}
    assert {r.layer_calls for r in sweep if r.passes == 3} == {6 + 2 * 2}  # 6 layers, 2 looped, 3 passes
    paired = run.evals()["loop_sweep_paired"]
    assert all(r.value == 0 for r in paired if r.passes == 3)  # k=3 vs itself
    kl = run.probes()["interpass_kl"].z
    assert all(abs(kl[i][i]) < 1e-6 for i in range(3))
