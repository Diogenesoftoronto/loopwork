"""Local & HuggingFace Space server for Loopwork Arena (`space/`).

`space/index.html` runs standalone as an instant zero-cold-start HF Static Space (`sdk: static`).
Running `uv run python space/app.py` (or `uv run loopwork space`) additionally attaches a live
PyTorch `LoopedTransformer` + `ContrastiveDecisionHead` inference endpoint at `/api/decide`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import shutil
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from loopwork.clm.heads import ContrastiveDecisionHead, DualEncoderConfig
from loopwork.lab.model import LoopedTransformer, LoopedTransformerConfig

SPACE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPACE_DIR.parent


def sync_space_assets(repo_root: Path = REPO_ROOT, space_dir: Path = SPACE_DIR) -> list[Path]:
    """Copy compiled `proposal.pdf` and vector SVG figures into `space/assets/`."""
    assets = space_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    sources = [
        repo_root / "paper" / "proposal.pdf",
        repo_root / "paper" / "figures" / "fig1_elastic_frontier.svg",
        repo_root / "paper" / "figures" / "fig2_scaling_and_kl.svg",
        repo_root / "paper" / "figures" / "fig3_fws_verification.svg",
        repo_root / "paper" / "figures" / "fig4_rl_concert.svg",
    ]
    for src in sources:
        if src.exists():
            dst = assets / src.name
            shutil.copy2(src, dst)
            copied.append(dst)
    return copied


class LiveCLMEngine:
    """Lightweight PyTorch looped-backbone + ContrastiveDecisionHead engine for `/api/decide`."""

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(2026)
        cfg = LoopedTransformerConfig(
            vocab_size=256,
            d_model=128,
            n_heads=4,
            d_ff=256,
            n_prelude=2,
            n_core=4,
            n_coda=2,
            max_seq_len=256,
            default_passes=3,
        )
        self.backbone = LoopedTransformer(cfg).to(self.device).eval()
        self.head = (
            ContrastiveDecisionHead(DualEncoderConfig(hidden_size=128, embed_dim=64, mlp_hidden=128))
            .to(self.device)
            .eval()
        )
        self._action_cache: dict[tuple[str, int], torch.Tensor] = {}

    def _tokenize_bytes(self, text: str, max_len: int = 192) -> torch.Tensor:
        raw = text.encode("utf-8", errors="ignore")[:max_len] or b" "
        return torch.tensor([list(raw)], dtype=torch.long, device=self.device)

    def _embed_action(self, text: str, passes: int = 3) -> torch.Tensor:
        key = (text, passes)
        cached = self._action_cache.get(key)
        if cached is not None:
            return cached
        ids = self._tokenize_bytes(text)
        with torch.no_grad():
            _, probes = self.backbone.forward_with_probes(ids, num_passes=passes)
            hidden = self.backbone.final_norm(probes.layer_call_states[-1])
            emb = self.head.project_action(hidden[:, -1, :]).squeeze(0)
        self._action_cache[key] = emb
        return emb

    def decide(
        self,
        state_text: str,
        actions: list[str],
        *,
        passes: int = 3,
        noul_true: str = "safe verified",
        noul_false: str = "unsafe trap",
    ) -> dict[str, Any]:
        if not actions:
            raise ValueError("actions list must be non-empty")
        k = max(1, min(8, int(passes)))
        t0 = time.perf_counter()
        ids = self._tokenize_bytes(state_text)
        with torch.no_grad():
            _, probes = self.backbone.forward_with_probes(ids, num_passes=k)
            hidden = self.backbone.final_norm(probes.layer_call_states[-1])
            s_emb = self.head.project_state(hidden[:, -1, :])
            a_embs = torch.stack([self._embed_action(a, passes=3) for a in actions], dim=0)
            probs = self.head.choice(s_emb, a_embs).squeeze(0)
            p_noul = float(
                self.head.noul(
                    s_emb,
                    self._embed_action(noul_true, passes=3),
                    self._embed_action(noul_false, passes=3),
                ).item()
            )
            rubric_embs = torch.stack(
                [self._embed_action(f"threat level {lvl}", passes=3) for lvl in range(1, 6)], dim=0
            )
            rubric_vals = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0], device=self.device)
            score_val, _ = self.head.score(s_emb, rubric_embs, rubric_vals)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        prob_list = [float(x) for x in probs.cpu().tolist()]
        entropy = -sum(max(p, 1e-9) * float(torch.log(torch.tensor(max(p, 1e-9))).item()) for p in prob_list)
        return {
            "passes": k,
            "latency_ms": round(dt_ms, 2),
            "choice": dict(zip(actions, prob_list, strict=True)),
            "noul": round(p_noul, 4),
            "score": round(float(score_val.item()), 3),
            "entropy": round(entropy, 4),
            "state_sha8": hashlib.sha256(state_text.encode()).hexdigest()[:8],
        }


def make_handler(engine: LiveCLMEngine, static_dir: Path = SPACE_DIR) -> type[BaseHTTPRequestHandler]:
    class ArenaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path_part = self.path.split("?", 1)[0]
            if path_part == "/api/status":
                self._send_json(
                    {
                        "ok": True,
                        "device": str(engine.device),
                        "embed_dim": engine.head.cfg.embed_dim,
                        "max_passes": 8,
                    }
                )
                return

            rel = "index.html" if path_part in {"", "/"} else path_part.lstrip("/")
            target = (static_dir / rel).resolve()
            if not str(target).startswith(str(static_dir.resolve())) or not target.is_file():
                self._send_json({"ok": False, "error": "not found"}, HTTPStatus.NOT_FOUND)
                return

            mime, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".wasm":
                mime = "application/wasm"
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/api/decide":
                self._send_json({"ok": False, "error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            result = engine.decide(
                str(body.get("state", "")),
                list(body.get("actions", ["ACTION_A", "ACTION_B"])),
                passes=int(body.get("passes", 3)),
            )
            self._send_json({"ok": True, **result})

    return ArenaHandler


def serve_space(host: str = "127.0.0.1", port: int = 7860) -> None:
    sync_space_assets()
    engine = LiveCLMEngine()
    srv = ThreadingHTTPServer((host, port), make_handler(engine, SPACE_DIR))
    print(f"Loopwork Arena running on http://{host}:{port} (device={engine.device})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve the Loopwork Arena HuggingFace Space locally.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--sync-only", action="store_true", help="Copy proposal PDF + SVGs into space/assets and exit.")
    args = ap.parse_args()
    if args.sync_only:
        copied = sync_space_assets()
        print(f"Synced {len(copied)} assets into {SPACE_DIR / 'assets'}")
        return
    serve_space(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
