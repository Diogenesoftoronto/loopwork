"""Check both branches against the stock Inkling forward on a real, tiny architecture."""

from __future__ import annotations

import pytest
import torch

from loopwork.clm.decision import letter_logits, trunk
from loopwork.clm.early_exit import early_exit
from loopwork.elastic.sampler import loop_passes
from loopwork.evals.tiny import tiny_mini

pytest.importorskip("transformers")


@pytest.mark.parametrize("look", [1, 2])
@torch.inference_mode()
def test_resume_matches_stock_and_does_not_recompute(look):
    model = tiny_mini()
    ids = torch.arange(1, 21).unsqueeze(0)
    letters = [10, 11, 12, 13]
    calls = []
    for threshold, depth in ((0.0, look), (1.0, 3)):
        with loop_passes(model, depth):
            h = trunk(model)(input_ids=ids, use_cache=False).last_hidden_state
            expected = letter_logits(model, h[:, -1], letters)
        calls.clear()
        hooks = [layer.register_forward_hook(lambda m, _i, _o: calls.append(m)) for layer in trunk(model).layers]
        try:
            logits, k, confidence = early_exit(model, ids, letters, look=look, threshold=threshold)
        finally:
            for hook in hooks:
                hook.remove()
        assert k == depth
        assert 0 < confidence < 1
        assert calls.count(trunk(model).layers[0]) == 1
        assert calls.count(trunk(model).layers[2]) == depth
        assert calls.count(trunk(model).layers[4]) == (1 if depth == look else 2)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
