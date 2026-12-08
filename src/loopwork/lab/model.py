"""Tiny looped decoder mirroring Inkling-2-Mini's prelude -> core(x k) -> coda architecture.

Each pass p >= 2 restarts from the prelude output h_pre and receives learned gated messages
from pass p-1's final core state and per-layer states.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

RestartMode = Literal["prelude_msg", "direct"]


@dataclass(slots=True, frozen=True)
class LoopedTransformerConfig:
    vocab_size: int = 128
    max_seq_len: int = 96
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 384
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    default_passes: int = 3
    dropout: float = 0.0
    rope_theta: float = 10000.0
    restart_mode: RestartMode = "prelude_msg"
    layer_messages: bool = True
    tie_embeddings: bool = True
    freeze_core: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class ParamCounts:
    unique_params: int
    trainable_params: int
    core_params: int
    non_core_params: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(slots=True)
class ProbeStates:
    layer_call_states: list[Tensor]
    layer_call_labels: list[str]
    pass_coda_logits: list[Tensor]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[Tensor, Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    seq_len = x.size(2)
    c = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    s = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            msg = f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            raise ValueError(msg)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        bsz, seq_len, channels = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
        return self.o_proj(y)


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        h = F.silu(gate) * up
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout)
        return self.down(h)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, d_ff, dropout=dropout)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class MessageInjector(nn.Module):
    """Bounded residual message projection from a previous pass state."""

    def __init__(self, d_model: int, init_scale: float = 0.5) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.full((d_model,), init_scale))

    def forward(self, prev_state: Tensor) -> Tensor:
        return self.gate * self.proj(self.norm(prev_state))


class LoopedTransformer(nn.Module):
    rope_cos: Tensor
    rope_sin: Tensor

    def __init__(self, cfg: LoopedTransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        self.prelude = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_prelude)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_core)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.n_coda)]
        )

        self.entry_msg: MessageInjector | None
        if cfg.restart_mode == "prelude_msg" and cfg.n_core > 0:
            self.pre_norm: RMSNorm | None = RMSNorm(cfg.d_model)
            self.entry_msg = MessageInjector(cfg.d_model, init_scale=1.0)
            self.layer_msgs = nn.ModuleList(
                [
                    MessageInjector(cfg.d_model, init_scale=0.25 / math.sqrt(max(1, cfg.n_core)))
                    for _ in range(cfg.n_core)
                ]
                if cfg.layer_messages
                else []
            )
        else:
            self.pre_norm = None
            self.entry_msg = None
            self.layer_msgs = nn.ModuleList()

        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()
        if cfg.freeze_core:
            self.freeze_core_weights()

    def _init_weights(self) -> None:
        depth = max(1, self.cfg.n_prelude + self.cfg.n_core * self.cfg.default_passes + self.cfg.n_coda)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = 0.02 / math.sqrt(2 * depth) if name.endswith(("o_proj", "down")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        # Keep inter-pass entry messages subspace-preserving at init (prevents pass-2 collapse)
        if self.entry_msg is not None:
            nn.init.eye_(self.entry_msg.proj.weight)
        for lm in self.layer_msgs:
            if isinstance(lm, MessageInjector):
                nn.init.zeros_(lm.proj.weight)

    def freeze_core_weights(self) -> None:
        """Freeze core blocks and inter-pass message projections at random initialization."""
        for p in self.core.parameters():
            p.requires_grad = False
        if self.entry_msg is not None:
            for p in self.entry_msg.parameters():
                p.requires_grad = False
        for p in self.layer_msgs.parameters():
            p.requires_grad = False

    def effective_depth(self, num_passes: int) -> int:
        return self.cfg.n_prelude + num_passes * self.cfg.n_core + self.cfg.n_coda

    def count_params(self) -> ParamCounts:
        seen: set[int] = set()
        total = 0
        trainable = 0
        for p in self.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
                if p.requires_grad:
                    trainable += p.numel()

        core_seen: set[int] = set()
        core_params = 0
        core_mods: list[nn.Module] = [self.core, self.layer_msgs]
        if self.entry_msg is not None:
            core_mods.append(self.entry_msg)
        for mod in core_mods:
            for p in mod.parameters():
                pid = id(p)
                if pid not in core_seen:
                    core_seen.add(pid)
                    core_params += p.numel()

        return ParamCounts(
            unique_params=total,
            trainable_params=trainable,
            core_params=core_params,
            non_core_params=total - core_params,
        )

    def project_to_logits(self, h: Tensor) -> Tensor:
        return self.lm_head(self.final_norm(h))

    def run_coda(self, h: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        for blk in self.coda:
            h = blk(h, cos, sin)
        return h

    def forward_with_probes(self, input_ids: Tensor, num_passes: int | None = None) -> tuple[Tensor, ProbeStates]:
        k = self.cfg.default_passes if num_passes is None else num_passes
        seq_len = input_ids.size(1)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        h = self.tok_emb(input_ids)
        layer_call_states: list[Tensor] = []
        layer_call_labels: list[str] = []
        pass_coda_logits: list[Tensor] = []

        for i, blk in enumerate(self.prelude):
            h = blk(h, cos, sin)
            layer_call_states.append(h.detach())
            layer_call_labels.append(f"pre{i}")

        h_pre = self.pre_norm(h) if self.pre_norm is not None else h
        prev_out: Tensor | None = None
        prev_layer_states: list[Tensor] | None = None

        for p in range(k):
            if p == 0:
                h_cur = h_pre
            elif self.cfg.restart_mode == "direct":
                if prev_out is None:
                    raise RuntimeError("prev_out missing on pass > 0")
                h_cur = prev_out
            else:
                if prev_out is None or self.entry_msg is None:
                    raise RuntimeError("entry_msg requires n_core > 0")
                h_cur = h_pre + self.entry_msg(prev_out)

            cur_layer_states: list[Tensor] = []
            for l_idx, blk in enumerate(self.core):
                if (
                    p > 0
                    and self.cfg.restart_mode == "prelude_msg"
                    and len(self.layer_msgs) > 0
                    and prev_layer_states is not None
                ):
                    h_cur = h_cur + self.layer_msgs[l_idx](prev_layer_states[l_idx])
                h_cur = blk(h_cur, cos, sin)
                cur_layer_states.append(h_cur)
                layer_call_states.append(h_cur.detach())
                layer_call_labels.append(f"p{p + 1}.c{l_idx}")

            prev_out = h_cur
            prev_layer_states = cur_layer_states
            h_pass_coda = self.run_coda(prev_out, cos, sin)
            pass_coda_logits.append(self.project_to_logits(h_pass_coda).detach())

        h = prev_out if prev_out is not None else h_pre
        for i, blk in enumerate(self.coda):
            h = blk(h, cos, sin)
            layer_call_states.append(h.detach())
            layer_call_labels.append(f"coda{i}")

        logits = self.project_to_logits(h)
        return logits, ProbeStates(
            layer_call_states=layer_call_states,
            layer_call_labels=layer_call_labels,
            pass_coda_logits=pass_coda_logits,
        )

    def forward_hidden(self, input_ids: Tensor, num_passes: int | None = None) -> Tensor:
        """Return post-coda `final_norm` hidden states `[B, T, H]` with live autograd gradients."""
        k = self.cfg.default_passes if num_passes is None else num_passes
        seq_len = input_ids.size(1)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        h = self.tok_emb(input_ids)
        for blk in self.prelude:
            h = blk(h, cos, sin)

        h_pre = self.pre_norm(h) if self.pre_norm is not None else h
        prev_out: Tensor | None = None
        prev_layer_states: list[Tensor] | None = None

        for p in range(k):
            if p == 0:
                h_cur = h_pre
            elif self.cfg.restart_mode == "direct":
                if prev_out is None:
                    raise RuntimeError("prev_out missing on pass > 0")
                h_cur = prev_out
            else:
                if prev_out is None or self.entry_msg is None:
                    raise RuntimeError("entry_msg requires n_core > 0")
                h_cur = h_pre + self.entry_msg(prev_out)

            cur_layer_states: list[Tensor] = []
            for l_idx, blk in enumerate(self.core):
                if (
                    p > 0
                    and self.cfg.restart_mode == "prelude_msg"
                    and len(self.layer_msgs) > 0
                    and prev_layer_states is not None
                ):
                    h_cur = h_cur + self.layer_msgs[l_idx](prev_layer_states[l_idx])
                h_cur = blk(h_cur, cos, sin)
                cur_layer_states.append(h_cur)

            prev_out = h_cur
            prev_layer_states = cur_layer_states

        h = prev_out if prev_out is not None else h_pre
        h = self.run_coda(h, cos, sin)
        return self.final_norm(h)

    def forward(self, input_ids: Tensor, num_passes: int | None = None) -> Tensor:
        return self.lm_head(self.forward_hidden(input_ids, num_passes=num_passes))

    def forward_all_pass_logits(
        self,
        input_ids: Tensor,
        k_min: int,
        k_max: int,
    ) -> list[Tensor]:
        """Run k_max passes once, returning coda logits (with gradients) for each pass in [k_min..k_max]."""
        seq_len = input_ids.size(1)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        h = self.tok_emb(input_ids)
        for blk in self.prelude:
            h = blk(h, cos, sin)

        h_pre = self.pre_norm(h) if self.pre_norm is not None else h
        prev_out: Tensor | None = None
        prev_layer_states: list[Tensor] | None = None
        out_logits: list[Tensor] = []

        for p in range(k_max):
            if p == 0:
                h_cur = h_pre
            elif self.cfg.restart_mode == "direct":
                if prev_out is None:
                    raise RuntimeError("prev_out missing on pass > 0")
                h_cur = prev_out
            else:
                if prev_out is None or self.entry_msg is None:
                    raise RuntimeError("entry_msg requires n_core > 0")
                h_cur = h_pre + self.entry_msg(prev_out)

            cur_layer_states: list[Tensor] = []
            for l_idx, blk in enumerate(self.core):
                if (
                    p > 0
                    and self.cfg.restart_mode == "prelude_msg"
                    and len(self.layer_msgs) > 0
                    and prev_layer_states is not None
                ):
                    h_cur = h_cur + self.layer_msgs[l_idx](prev_layer_states[l_idx])
                h_cur = blk(h_cur, cos, sin)
                cur_layer_states.append(h_cur)

            prev_out = h_cur
            prev_layer_states = cur_layer_states
            if p + 1 >= k_min:
                out_logits.append(self.project_to_logits(self.run_coda(prev_out, cos, sin)))

        return out_logits
