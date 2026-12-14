"""Local & HuggingFace Space server for Loopwork Arena (`space/`).

`space/index.html` runs standalone as an instant zero-cold-start HF Static Space (`sdk: static`).
Running `uv run python space/app.py` (or `uv run loopwork space`) additionally attaches:
  * `/v1/systemone` — drop-in SystemOne decision endpoint (`choice`, `noul`, `score`),
  * `/api/providers` & `/api/arena/decide` — unified live adapter for SubQ Snap, TypeSafe Jev,
    Baseten Decision Models (`joey-2b`, `elephant-9b`, `mammoth-27b`, `bison-31b`), CoT LLMs, and
    Loopwork Elastic Looped CLMs (`k=1..4` & `Auto-k`),
  * `/api/decide` — direct PyTorch `LoopedTransformer` + `ContrastiveDecisionHead` endpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import shutil
import subprocess
import time
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from loopwork.arena.combat import run_elo_tournament
from loopwork.arena.providers import DecisionProviderRegistry, LoopworkSystemOneEngine
from loopwork.clm.heads import ContrastiveDecisionHead, DualEncoderConfig
from loopwork.lab.model import LoopedTransformer, LoopedTransformerConfig

SPACE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPACE_DIR.parent


def sync_space_assets(repo_root: Path = REPO_ROOT, space_dir: Path = SPACE_DIR) -> list[Path]:
    """Copy the paper, evidence, historical proposal and figures into `space/assets/`."""
    assets = space_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    sources = [
        repo_root / "paper" / "paper.pdf",
        repo_root / "paper" / "results.json",
        repo_root / "paper" / "order_eval.json",
        repo_root / "paper" / "controls.json",
        repo_root / "paper" / "deadlines.json",
        repo_root / "paper" / "serving.json",
        repo_root / "paper" / "levels.json",
        repo_root / "paper" / "figures" / "routes.svg",
        repo_root / "paper" / "figures" / "depth.svg",
        repo_root / "paper" / "proposal.pdf",
        repo_root / "paper" / "figures" / "fig1_elastic_frontier.svg",
        repo_root / "paper" / "figures" / "fig2_scaling_and_kl.svg",
        repo_root / "paper" / "figures" / "fig3_fws_verification.svg",
        repo_root / "paper" / "figures" / "fig4_rl_concert.svg",
        repo_root / "paper" / "figures" / "fig5_ood_novel_games.svg",
    ]
    for src in sources:
        if src.exists():
            dst = assets / src.name
            shutil.copy2(src, dst)
            copied.append(dst)
    copied.extend(sync_media_kit(repo_root, assets / "media"))
    return copied


def sync_media_kit(repo_root: Path, dest: Path) -> list[Path]:
    """Copy `media/` posts and stills into the Space, plus light 720p previews of each cut.

    The upload masters in `media/` stay full quality (1080p60 video, PNG stills). The
    Space ships through the Halo sync, which caps each file at 9.5 MB and the whole
    tree at 50 MB, so stills become JPEGs and each cut is re-encoded small.
    """
    from PIL import Image

    media = repo_root / "media"
    out: list[Path] = []
    for src in sorted((media / "posts").glob("*")):
        if src.suffix in {".json", ".md"}:
            dst = dest / "posts" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            out.append(dst)
    stills = ("og-1200x630", "x-1600x900", "linkedin-1200x627", "youtube-thumb-1280x720", "square-1080")
    for name in stills:
        src = media / "images" / f"{name}.png"
        if src.exists():
            dst = dest / "images" / f"{name}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.open(src).convert("RGB").save(dst, quality=90, subsampling=0, optimize=True, progressive=True)
            out.append(dst)
    masters = sorted((media / "video").glob("loopwork-*.mp4"))
    if masters:
        from loopwork.arena.broadcast import _ffmpeg_with_x264

        ff = _ffmpeg_with_x264()
        for src in masters:
            dst = dest / "video" / src.name
            if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
                out.append(dst)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            landscape = "16x9" in src.name
            scale = "scale=-2:720" if landscape else "scale=720:-2"
            cap = "1100k" if landscape else "900k"
            subprocess.run(
                [*ff, "-v", "error", "-y", "-i", str(src), "-vf", f"fps=30,{scale}:flags=lanczos",
                 "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-maxrate", cap, "-bufsize", "2M",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
                check=True,
            )  # fmt: skip
            out.append(dst)
    return out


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


def _discover_local_q3_paks(repo_root: Path = REPO_ROOT) -> tuple[list[dict[str, Any]], dict[tuple[str, int], Path]]:
    """Build an `ioquake3.js`-compatible `/assets/manifest.json` index from local gitignored `build/` paks."""
    candidates: list[tuple[str, Path]] = [
        ("baseq3/pak0.pk3", repo_root / "build" / "q3ademo" / "demoq3" / "pak0.pk3"),
    ]
    patch_base = repo_root / "build" / "q3patch" / "quake3-latest-pk3s" / "baseq3"
    for idx in range(1, 9):
        p = patch_base / f"pak{idx}.pk3"
        if p.is_file():
            candidates.append((f"baseq3/pak{idx}.pk3", p))

    manifest: list[dict[str, Any]] = []
    lookup: dict[tuple[str, int], Path] = {}
    for logical_name, path in candidates:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        crc = zlib.crc32(raw) & 0xFFFFFFFF
        manifest.append(
            {
                "name": logical_name,
                "compressed": len(raw),
                "checksum": crc,
            }
        )
        lookup[(logical_name, crc)] = path
    return manifest, lookup


_Q3_ASSET_RE = re.compile(r"^/assets/(.+/)?(\d+)-([^/]+\.pk3)$")


def make_handler(
    engine: LiveCLMEngine,
    static_dir: Path = SPACE_DIR,
    *,
    registry: DecisionProviderRegistry | None = None,
) -> type[BaseHTTPRequestHandler]:
    arena_reg = registry or DecisionProviderRegistry(
        loopwork_engine=LoopworkSystemOneEngine(device=str(engine.device), train_steps=80)
    )
    q3_cache: dict[str, Any] = {"ready": False, "manifest": [], "lookup": {}}

    def _get_q3_assets() -> tuple[list[dict[str, Any]], dict[tuple[str, int], Path]]:
        if not q3_cache["ready"]:
            mf, lk = _discover_local_q3_paks()
            q3_cache["manifest"] = mf
            q3_cache["lookup"] = lk
            q3_cache["ready"] = True
        return q3_cache["manifest"], q3_cache["lookup"]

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
                live_providers = [p["id"] for p in arena_reg.status_catalog() if p["live"]]
                self._send_json(
                    {
                        "ok": True,
                        "device": str(engine.device),
                        "embed_dim": engine.head.cfg.embed_dim,
                        "max_passes": 8,
                        "systemone": True,
                        "live_providers": live_providers,
                    }
                )
                return

            if path_part == "/api/providers":
                self._send_json({"ok": True, "providers": arena_reg.status_catalog()})
                return

            if path_part == "/assets/manifest.json":
                manifest, _ = _get_q3_assets()
                raw_mf = json.dumps(manifest).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw_mf)))
                self.end_headers()
                self.wfile.write(raw_mf)
                return

            m_pak = _Q3_ASSET_RE.match(path_part)
            if m_pak is not None:
                _, lookup = _get_q3_assets()
                prefix = m_pak.group(1) or ""
                crc_val = int(m_pak.group(2))
                fname = m_pak.group(3)
                pak_file = lookup.get((f"{prefix}{fname}", crc_val))
                if pak_file is None or not pak_file.is_file():
                    self._send_json({"ok": False, "error": "pak not found"}, HTTPStatus.NOT_FOUND)
                    return
                pak_bytes = pak_file.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pak_bytes)))
                self.end_headers()
                self.wfile.write(pak_bytes)
                return

            rel = "index.html" if path_part in {"", "/"} else path_part.lstrip("/")
            target = (static_dir / rel).resolve()
            if not str(target).startswith(str(static_dir.resolve())) or not target.is_file():
                self._send_json({"ok": False, "error": "not found"}, HTTPStatus.NOT_FOUND)
                return

            mime, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".wasm":
                mime = "application/wasm"
            elif target.suffix == ".webm":
                mime = "video/webm"
            elif target.suffix == ".mp4":
                mime = "video/mp4"
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            path_part = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")

            if path_part == "/api/decide":
                result = engine.decide(
                    str(body.get("state", "")),
                    list(body.get("actions", ["ACTION_A", "ACTION_B"])),
                    passes=int(body.get("passes", 3)),
                )
                self._send_json({"ok": True, **result})
                return

            if path_part == "/v1/systemone":
                s1 = arena_reg.engine.evaluate_systemone(
                    str(body.get("state", "")),
                    dict(body.get("questions", {})),
                    model=str(body.get("model", "inkling-loopwork-auto")),
                )
                self._send_json(s1)
                return

            if path_part == "/api/arena/decide":
                pid = str(body.get("provider_id", "loopwork-auto"))
                raw_crit = body.get("criteria")
                if isinstance(raw_crit, dict):
                    criteria = {str(k): (str(v) if v is not None else None) for k, v in raw_crit.items()}
                else:
                    acts = [str(x) for x in body.get("actions", ["ACTION_A", "ACTION_B"])]
                    criteria = {a: a for a in acts}
                dec = arena_reg.decide(
                    pid,
                    str(body.get("state", "")),
                    instructions=str(body.get("instructions", "Select optimal tactical action.")),
                    criteria=criteria,
                    noul_instructions=body.get("noul_instructions"),
                    score_criteria=body.get("score_criteria"),
                )
                self._send_json({"ok": True, **dec.to_dict()})
                return

            if path_part == "/api/arena/tournament":
                pids = [
                    str(x)
                    for x in body.get(
                        "providers",
                        ["loopwork-auto", "baseten-mammoth-27b", "typesafe-jev", "subq-snap"],
                    )
                ]
                n_matches = max(1, min(20, int(body.get("matches", 6))))
                tourney = run_elo_tournament(arena_reg, pids, n_matches=n_matches, match_duration_s=20.0)
                self._send_json({"ok": True, **tourney})
                return

            self._send_json({"ok": False, "error": "unknown endpoint"}, HTTPStatus.NOT_FOUND)

    return ArenaHandler


def serve_space(
    host: str = "127.0.0.1",
    port: int = 7860,
    *,
    baseten_key_file: Path | None = None,
) -> None:
    sync_space_assets()
    engine = LiveCLMEngine()
    registry = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    srv = ThreadingHTTPServer((host, port), make_handler(engine, SPACE_DIR, registry=registry))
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
    ap.add_argument("--baseten-key-file", type=Path, default=None)
    ap.add_argument(
        "--sync-only", action="store_true", help="Copy papers, evidence and figures into space/assets and exit."
    )
    args = ap.parse_args()
    if args.sync_only:
        copied = sync_space_assets()
        print(f"Synced {len(copied)} assets into {SPACE_DIR / 'assets'}")
        return
    serve_space(host=args.host, port=args.port, baseten_key_file=args.baseten_key_file)


if __name__ == "__main__":
    main()
