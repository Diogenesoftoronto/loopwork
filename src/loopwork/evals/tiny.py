"""A toy-size Inkling-2-Mini (the real transformers class, random weights) for local smoke runs."""

from __future__ import annotations

from typing import Any

VOCAB = 1000


class CharTokenizer:
    """Characters -> ids in [1, VOCAB); 0 is BOS. Enough for the generated arithmetic tasks."""

    bos_token_id = 0
    eos_token_id = None

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) % (VOCAB - 1) + 1 for c in text]}


def tiny_mini(seed: int = 0, *, passes: int = 3) -> Any:
    """6 layers (2 looped, `passes` times), 4 experts top-2, hidden 64: same code path as Mini."""
    import torch
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    torch.manual_seed(seed)
    params: dict[str, Any] = dict(
        hidden_size=64, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_head_dim=16, swa_num_attention_heads=4, swa_num_key_value_heads=2, vocab_size=VOCAB,
        unpadded_vocab_size=VOCAB, n_routed_experts=4, num_experts_per_tok=2, intermediate_size=32,
        n_layers_per_attn_res_block=2, local_layer_ids=[0, 2, 4], loop_layer_index_start=2, loop_layer_index_end=4,
        loop_num_passes=passes, loop_gate_rank=8, eos_token_id=None,
    )  # fmt: skip
    cfg = Inkling2LoopTextConfig(**params)
    cfg._experts_implementation = "eager"  # ROCm lacks torch._grouped_mm; eager runs on CPU, ROCm, and CUDA
    return Inkling2LoopForCausalLM(cfg).eval()
