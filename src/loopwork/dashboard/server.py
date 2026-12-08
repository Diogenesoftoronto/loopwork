"""Pure-stdlib ThreadingHTTPServer for the Halo research dashboard."""

from __future__ import annotations

import mimetypes
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from loopwork.dashboard import store
from loopwork.schema import Run


@dataclass(slots=True, frozen=True)
class DashboardConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    runs_dir: Path = Path("runs")
    static_dir: Path | None = None
    budget_usd: float = 450.0


def _build_mimetypes() -> mimetypes.MimeTypes:
    mt = mimetypes.MimeTypes()
    mt.add_type("application/javascript", ".js")
    mt.add_type("application/javascript", ".mjs")
    mt.add_type("text/css", ".css")
    mt.add_type("font/woff2", ".woff2")
    mt.add_type("image/svg+xml", ".svg")
    return mt


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, config: DashboardConfig) -> None:
        self.config = config
        self.runs_dir = config.runs_dir.resolve()
        self.static_dir = (config.static_dir or store.default_static_dir()).resolve()
        self.mime = _build_mimetypes()
        super().__init__((config.host, config.port), DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    @property
    def _dash(self) -> DashboardServer:
        assert isinstance(self.server, DashboardServer)
        return self.server

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(
        self,
        payload: bytes,
        content_type: str,
        *,
        status: int = HTTPStatus.OK,
        cache: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _send_json(self, obj: Any, *, status: int = HTTPStatus.OK) -> None:
        raw = store.json_dumps(obj).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status=status)

    def _serve_file(self, path: Path, *, cache: str = "no-cache") -> None:
        if not path.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "File not found")
            return
        ctype, _ = self._dash.mime.guess_type(str(path))
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        try:
            content = path.read_bytes()
        except OSError:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "Failed to read asset")
            return
        self._send_bytes(content, ctype, cache=cache)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._serve_file(self._dash.static_dir / "index.html", cache="no-cache")
            return

        if path.startswith("/static/"):
            rel = path.removeprefix("/static/")
            target = (self._dash.static_dir / rel).resolve()
            if not target.is_relative_to(self._dash.static_dir):
                self._send_error_json(HTTPStatus.FORBIDDEN, "Invalid static path")
                return
            cache = "public, max-age=86400" if "/vendor/" in path else "no-cache"
            self._serve_file(target, cache=cache)
            return

        if path.startswith("/api/"):
            self._handle_api(path, query)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown path: {path}")

    @staticmethod
    def _parse_offset(query: dict[str, list[str]]) -> int:
        raw = query.get("offset", ["0"])[0]
        try:
            return max(0, int(raw))
        except ValueError:
            return 0

    def _handle_api(self, path: str, query: dict[str, list[str]]) -> None:
        runs_dir = self._dash.runs_dir
        parts = [p for p in path.split("/") if p]

        if parts == ["api", "health"]:
            self._send_json(
                {
                    "ok": True,
                    "runs_dir": str(runs_dir),
                    "server_time": datetime.now(UTC).isoformat(),
                }
            )
            return

        if parts == ["api", "runs"]:
            summaries = store.list_run_summaries(runs_dir, include_demo=True)
            self._send_json(
                {
                    "runs": [asdict(s) for s in summaries],
                    "budget_usd": self._dash.config.budget_usd,
                    "runs_dir": str(runs_dir),
                    "server_time": datetime.now(UTC).isoformat(),
                    "static": False,
                }
            )
            return

        if parts == ["api", "evals"]:
            bundles = store.load_all_evals(runs_dir, include_demo=True)
            self._send_json({"evals": [asdict(b) for b in bundles]})
            return

        if parts == ["api", "deadfish"]:
            self._send_json(store.compute_deadfish_report(runs_dir, include_demo=True))
            return

        if len(parts) >= 4 and parts[0] == "api" and parts[1] == "runs":
            self._handle_run_resource(runs_dir, parts[2], parts[3], parts[4:], query)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: {path}")

    def _handle_run_resource(
        self,
        runs_dir: Path,
        run_key: str,
        resource: str,
        rest: list[str],
        query: dict[str, list[str]],
    ) -> None:
        run = store.find_run(runs_dir, run_key)
        if run is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Run not found: {run_key}")
            return

        if resource == "metrics" and not rest:
            chunk = store.read_metrics_chunk(run, offset=self._parse_offset(query))
            self._send_json(asdict(chunk))
            return

        if resource == "samples" and not rest:
            chunk = store.read_samples_chunk(run, offset=self._parse_offset(query))
            self._send_json(asdict(chunk))
            return

        if resource == "evals":
            self._handle_run_evals(run, rest)
            return

        if resource == "probes":
            self._handle_run_probes(run, rest)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown run resource: {resource}")

    def _handle_run_evals(self, run: Run, rest: list[str]) -> None:
        evals = store.load_run_evals_dict(run)
        if not rest:
            self._send_json({"dir_name": run.dir.name, "evals": evals})
            return
        if len(rest) == 1:
            ename = rest[0]
            if ename not in evals:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Eval not found: {ename}")
                return
            self._send_json({"dir_name": run.dir.name, "name": ename, "data": evals[ename]})
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "Invalid eval path")

    def _handle_run_probes(self, run: Run, rest: list[str]) -> None:
        if not rest:
            names = sorted(run.probes().keys())
            self._send_json({"dir_name": run.dir.name, "probes": names})
            return
        if len(rest) == 1:
            pname = rest[0]
            probe = store.load_run_probe(run, pname)
            if probe is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Probe not found: {pname}")
                return
            self._send_json({"dir_name": run.dir.name, "name": pname, "data": asdict(probe)})
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "Invalid probe path")


def serve_dashboard(config: DashboardConfig) -> None:
    config.runs_dir.mkdir(parents=True, exist_ok=True)
    server = DashboardServer(config)
    url = f"http://{config.host}:{config.port}"
    print(f"Halo Research Dashboard listening on {url}", flush=True)
    print(f"Reading runs from: {server.runs_dir}", flush=True)
    print(f"Budget meter default: ${config.budget_usd:.2f}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()
