"""Batch-one confidence exit for Inkling-2-Mini. No generated tokens and no KV cache.

Continue from a completed pass, without repeating the prefix or the earlier passes.
The block-state and message conventions follow Inkling2LoopTextModel.forward
(Transformers 5.24.1, Hugging Face, Apache-2.0). All layers are the original modules.
"""

from __future__ import annotations

from typing import Any

import torch

from loopwork.clm.decision import letter_logits, trunk


@torch.inference_mode()
def early_exit(
    model: Any, ids: torch.Tensor, letters: list[int], *, look: int, limit: int = 3, threshold: float = 0.9
) -> tuple[torch.Tensor, int, float]:
    """Read at look, then run to limit only if the most likely letter is below threshold."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as ink

    if model.training or ids.ndim != 2 or len(ids) != 1 or not 0 < look < limit or not 0 <= threshold <= 1:
        raise ValueError("Use one unpadded prompt in eval mode, 0 < look < limit and a probability threshold")
    net = trunk(model)
    config = net.config
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    prefix = net.embed_tokens(ids)
    positions = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
    mask_args = dict(config=config, inputs_embeds=prefix, attention_mask=None, cache=None, position_ids=positions)
    masks = {
        "full_attention": ink.create_causal_mask(**mask_args),
        "sliding_attention": ink.create_sliding_window_causal_mask(**mask_args),
    }
    conv_mask = ink.create_recurrent_attention_mask(**mask_args)
    distances = {
        kind: ink.get_relative_distance(prefix, None, is_sliding=kind == "sliding_attention") for kind in masks
    }

    def run(span, hidden, blocks, previous=None):
        for index, layer in enumerate(span):
            message = () if previous is None else (net.message_input(*previous, index),)
            new = layer(
                hidden,
                blocks,
                *message,
                attention_mask=masks[layer.attention_type],
                relative_distance=distances[layer.attention_type],
                conv_mask=conv_mask,
                cache=None,
                position_ids=positions,
            )
            if layer.is_block_boundary:
                blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
            hidden = new
        return hidden, blocks

    # The loop restarts at the prefix each time. Only the previous pass's messages change.
    initial = run(net.layers[:start], prefix, prefix.new_empty(1, ids.size(1), 0, prefix.size(-1)))
    skip = initial[1].size(-2) + 1
    previous = None
    confidence = 0.0
    for k in range(1, limit + 1):
        h, b = run(net.layers[start:end], *initial, previous)
        previous = (b[..., skip:, :], h)
        if k in (look, limit):
            # Reading the suffix never overwrites the state needed to continue.
            out, states = run(net.layers[end:], h, b)
            last = net.norm(net.final_input(states, out)[0]).to(prefix.dtype)[:, -1]
            logits = letter_logits(model, last, letters)
            if k == look:
                confidence = float(logits.softmax(-1).max())
                if confidence >= threshold:
                    return logits, k, confidence
            else:
                return logits, k, confidence
    raise RuntimeError("Missing final read")
