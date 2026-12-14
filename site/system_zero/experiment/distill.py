"""Rebuild the compact, static English token table from bge-small-en-v1.5.
Pass the directory containing model.safetensors and vocab.txt. Requires
Python 3.12, torch (CPU is fine), numpy and safetensors. No network access.
"""

import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as nn
from safetensors.torch import load_file

torch.set_num_threads(6)
root = Path(sys.argv[1])
out = Path(__file__).parent / "assets"
weights = load_file(str(root / "model.safetensors"))
vocab = (root / "vocab.txt").read_text().splitlines()
ids = [i for i, piece in enumerate(vocab) if re.fullmatch(r"(?:##)?[a-z0-9]+", piece)]


def layernorm(h, name):
    return nn.layer_norm(h, (384,), weights[name + ".weight"], weights[name + ".bias"], 1e-12)


@torch.inference_mode()
def encode(index):
    # Every WordPiece appears in the same context: [CLS] piece [SEP].
    x = torch.tensor([[101, i, 102] for i in index])
    h = weights["embeddings.word_embeddings.weight"][x]
    h += weights["embeddings.token_type_embeddings.weight"][0]
    h += weights["embeddings.position_embeddings.weight"][:3]
    h = layernorm(h, "embeddings.LayerNorm")
    for block in range(12):

        def dense(t, name, block=block):
            key = f"encoder.layer.{block}." + name
            return nn.linear(t, weights[key + ".weight"], weights[key + ".bias"])

        q, k, v = (
            dense(h, "attention.self." + name).reshape(len(x), 3, 12, 32).transpose(1, 2)
            for name in ("query", "key", "value")
        )
        ctx = nn.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(len(x), 3, 384)
        h = layernorm(h + dense(ctx, "attention.output.dense"), f"encoder.layer.{block}.attention.output.LayerNorm")
        ff = dense(nn.gelu(dense(h, "intermediate.dense")), "output.dense")
        h = layernorm(h + ff, f"encoder.layer.{block}.output.LayerNorm")
    return nn.normalize(h[:, 0, :])


X = torch.cat([encode(ids[i : i + 384]) for i in range(0, len(ids), 384)])
X -= X.mean(0)
e, basis = torch.linalg.eigh(X.T @ X)
Z = X @ basis.flip(1)[:, :96]
# Row-wise scale cancels when each token is unit-normalized at load time.
quantized = (Z / Z.abs().amax(1, keepdim=True) * 127).round().to(torch.int8)
(out / "words.json").write_text(json.dumps([vocab[i] for i in ids], separators=(",", ":")))
(out / "vectors.bin").write_bytes(quantized.numpy().tobytes())
print("Tokens", len(ids), "PCA variance retained", float(e[-96:].sum() / e.sum()))
