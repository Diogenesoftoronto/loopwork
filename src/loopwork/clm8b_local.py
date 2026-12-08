"""Local stand-in for `vllm serve Qwen/Qwen3-8B --runner pooling` on a 16 GB GPU.

CLM-8B (`Contrastive-LM/CLM-v0.1-8B`) is a small contrastive head on top of frozen Qwen3-8B
embeddings. Upstream serves the encoder with vLLM. vLLM needs the full 16.4 GB of bf16 weights
on one GPU; a 16 GB consumer card (RX 6950 XT, ROCm) can't fit them.

This server reproduces vLLM's pooling path for a causal LM converted to an embedder:
the final-norm hidden state of the last prompt token, L2-normalised, with
`truncate_prompt_tokens` keeping the last N tokens. All 36 decoder layers run in bf16 on the GPU;
only the token-embedding table (a lookup, ~1.2 GB) stays in host memory.

It speaks the OpenAI `/v1/embeddings` subset that `clm.Embedder` uses, so stock `clm-serve`
runs on top of it unchanged:

    uv run python -m loopwork.clm8b_local --port 8090 &
    clm-serve --emb-url http://127.0.0.1:8090/v1/embeddings --device cpu
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "Qwen/Qwen3-8B"


class Qwen3LastTokenEmbedder:
    def __init__(self, model_id: str = MODEL_ID, device: str = "cuda") -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tok: Any = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        model.eval()
        self.embed_tokens: torch.nn.Module = model.embed_tokens  # stays on CPU
        model.embed_tokens = torch.nn.Identity()
        self.model = model.to(device)
        self.device = device
        self.lock = threading.Lock()

    @torch.inference_mode()
    def embed(self, texts: list[str], truncate: int | None) -> tuple[list[np.ndarray], int]:
        out: list[np.ndarray] = []
        n_tokens = 0
        with self.lock:
            for text in texts:
                ids = self.tok(text, add_special_tokens=True)["input_ids"]
                if truncate and len(ids) > truncate:
                    ids = ids[-truncate:]
                n_tokens += len(ids)
                id_t = torch.tensor([ids], dtype=torch.long)
                x = self.embed_tokens(id_t).to(self.device)
                h = self.model(inputs_embeds=x, use_cache=False).last_hidden_state[0, -1].float()
                out.append(F.normalize(h, dim=-1).cpu().numpy().astype(np.float32))
        return out, n_tokens


def make_handler(embedder: Qwen3LastTokenEmbedder, served_name: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/models"):
                self._send(200, {"object": "list", "data": [{"id": served_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/embeddings":
                self._send(404, {"error": "not found"})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            t0 = time.perf_counter()
            vecs, n_tok = embedder.embed([str(t) for t in texts], body.get("truncate_prompt_tokens"))
            b64 = body.get("encoding_format") == "base64"
            data = [
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": base64.b64encode(v.tobytes()).decode() if b64 else v.tolist(),
                }
                for i, v in enumerate(vecs)
            ]
            self._send(
                200,
                {
                    "object": "list",
                    "model": served_name,
                    "data": data,
                    "usage": {"prompt_tokens": n_tok, "total_tokens": n_tok},
                    "encoder_ms": round((time.perf_counter() - t0) * 1000, 2),
                },
            )

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--served-model-name", default="qwen3-8b")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    emb = Qwen3LastTokenEmbedder(args.model, args.device)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(emb, args.served_model_name))
    print(f"[clm8b-local] {args.model} last-token embeddings on {args.device} at :{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
