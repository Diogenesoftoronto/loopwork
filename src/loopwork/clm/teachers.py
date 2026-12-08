"""HTTP clients for `/v1/systemone` decision models (SubQ Snap, TypeSafe Jev, Baseten) and CoT LLMs.

SubQ Snap (`api.subq.ai`), TypeSafe Jev (`api.typesafe.ai`), and Baseten Decision Models
(`inference.baseten.co`) all expose the structured `/v1/systemone` wire protocol (`state` + typed
`questions` of kind `choice`, `noul`, and `score`). Uses stdlib `http.client` keep-alive TLS sockets
and `urllib.request` so the clients work identically inside Halo containers and locally without extra
dependencies. Secrets are read exclusively from environment variables or local secret files.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BASETEN_DECISION_MODELS: tuple[str, ...] = (
    "decision-models/baseten-joey-2b-latest",
    "decision-models/baseten-elephant-9b-latest",
    "decision-models/baseten-mammoth-27b-latest",
    "decision-models/baseten-bison-latest",
    "decision-models/baseten-groundhog-latest",
)


@dataclass(slots=True, frozen=True)
class DecisionResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float | None
    raw: dict[str, Any]
    latency_ms: float = 0.0
    noul: float | None = None
    score: float | None = None
    model: str = ""


@dataclass(slots=True, frozen=True)
class SystemOneBatchResult:
    model: str
    answers: dict[str, dict[str, Any]]
    latency_ms: float
    usage: dict[str, int] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _resolve_api_key(
    api_key: str | None,
    *,
    env_vars: Sequence[str],
    key_file: Path | str | None = None,
    key_file_env: str | None = None,
) -> str:
    if api_key and api_key.strip():
        return api_key.strip()
    for var in env_vars:
        val = os.environ.get(var, "").strip()
        if val:
            return val
    candidate_file = key_file or (os.environ.get(key_file_env, "").strip() if key_file_env else "")
    if candidate_file:
        p = Path(candidate_file)
        if p.is_file():
            return p.read_text().strip()
    names = " / ".join(env_vars)
    raise ValueError(f"API key required (set {names} or pass key_file)")


class _KeepAliveJSONPoster:
    """Thread-safe HTTPS keep-alive JSON POST helper for realistic steady-state inference latency."""

    def __init__(self, url: str, *, api_key: str, timeout: float = 60.0) -> None:
        parsed = urllib.parse.urlsplit(url)
        self._url = url
        self._scheme = parsed.scheme or "https"
        self._host = parsed.netloc
        self._path = parsed.path or "/"
        if parsed.query:
            self._path = f"{self._path}?{parsed.query}"
        self._key = api_key
        self._timeout = timeout
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def _connect(self) -> http.client.HTTPConnection:
        if self._scheme == "http":
            return http.client.HTTPConnection(self._host, timeout=self._timeout)
        return http.client.HTTPSConnection(self._host, timeout=self._timeout)

    def post(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        with self._lock:
            for attempt in range(4):
                t0 = time.perf_counter()
                try:
                    if self._conn is None:
                        self._conn = self._connect()
                    self._conn.request("POST", self._path, body=body, headers=headers)
                    resp = self._conn.getresponse()
                    raw_bytes = resp.read()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status in (429, 502, 503, 504) and attempt < 3:
                        retry_hdr = resp.getheader("Retry-After")
                        wait_s = float(retry_hdr) if (retry_hdr and retry_hdr.isdigit()) else (1.8 * (2**attempt))
                        time.sleep(min(wait_s, 10.0))
                        continue
                    if resp.status >= 400:
                        msg = raw_bytes.decode("utf-8", errors="replace")[:400]
                        raise RuntimeError(f"HTTP {resp.status} from {self._url}: {msg}")
                    return json.loads(raw_bytes.decode("utf-8")), dt_ms
                except (http.client.HTTPException, OSError, TimeoutError):
                    if self._conn is not None:
                        with contextlib.suppress(Exception):
                            self._conn.close()
                        self._conn = None
                    if attempt == 3:
                        break
        # Fallback to one-shot urllib request if keep-alive socket failed twice
        t0 = time.perf_counter()
        raw = _post_json(self._url, payload, api_key=self._key, timeout=self._timeout)
        return raw, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                with contextlib.suppress(Exception):
                    self._conn.close()
                self._conn = None


def _post_json(url: str, payload: Mapping[str, Any], *, api_key: str, timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class SystemOneClient:
    """Universal `/v1/systemone` client shared by SubQ Snap, TypeSafe Jev, and Baseten Decision Models."""

    BASE_URL: str = "https://api.subq.ai/v1/systemone"
    ENV_VARS: tuple[str, ...] = ("SYSTEMONE_API_KEY",)
    KEY_FILE_ENV: str | None = None

    def __init__(
        self,
        api_key: str | None = None,
        *,
        key_file: Path | str | None = None,
        model: str,
        base_url: str | None = None,
        timeout: float = 45.0,
    ) -> None:
        self._key = _resolve_api_key(
            api_key,
            env_vars=self.ENV_VARS,
            key_file=key_file,
            key_file_env=self.KEY_FILE_ENV,
        )
        self.model = model
        self.base_url = base_url or self.BASE_URL
        self.timeout = timeout
        self._poster = _KeepAliveJSONPoster(self.base_url, api_key=self._key, timeout=timeout)

    def evaluate(
        self,
        state: str | Mapping[str, Any] | Sequence[Any],
        questions: Mapping[str, Mapping[str, Any]],
        *,
        model: str | None = None,
    ) -> SystemOneBatchResult:
        """Evaluate 1..256 typed questions (`choice`, `noul`, `score`) in one single-pass request."""
        target_model = model or self.model
        payload = {
            "model": target_model,
            "state": state,
            "questions": {k: dict(v) for k, v in questions.items()},
        }
        raw, dt_ms = self._poster.post(payload)
        answers = {str(k): dict(v) for k, v in raw.get("answers", {}).items()}
        usage_raw = raw.get("usage", {})
        usage = {str(k): int(v) for k, v in usage_raw.items() if isinstance(v, int | float)}
        return SystemOneBatchResult(
            model=str(raw.get("model", target_model)),
            answers=answers,
            latency_ms=dt_ms,
            usage=usage,
            raw=raw,
        )

    def decide(
        self,
        state: str,
        *,
        instructions: str = "Select the best action for the current state.",
        criteria: Mapping[str, str | None],
        question_id: str = "decision",
        noul_instructions: str | None = None,
        noul_criteria: Mapping[str, str] | None = None,
        score_instructions: str | None = None,
        score_criteria: Sequence[str] | None = None,
        model: str | None = None,
    ) -> DecisionResult:
        questions: dict[str, dict[str, Any]] = {
            question_id: {
                "type": "choice",
                "instructions": instructions,
                "criteria": dict(criteria),
            }
        }
        if noul_instructions is not None:
            q_noul: dict[str, Any] = {"type": "noul", "instructions": noul_instructions}
            if noul_criteria is not None:
                q_noul["criteria"] = dict(noul_criteria)
            questions["noul_gate"] = q_noul
        if score_criteria is not None:
            questions["score_rubric"] = {
                "type": "score",
                "instructions": score_instructions or "Rate severity along the ordered rubric.",
                "criteria": list(score_criteria),
            }

        batch = self.evaluate(state, questions, model=model)
        ans = batch.answers[question_id]
        probs = {str(k): float(v) for k, v in ans.get("probabilities", {}).items()}
        if not probs and "choice" in ans:
            probs = {str(ans["choice"]): 1.0}
        conf = float(ans["confidence"]) if ans.get("confidence") is not None else None
        noul_val: float | None = None
        if "noul_gate" in batch.answers:
            ng = batch.answers["noul_gate"]
            raw_n = ng.get("noul", ng.get("probability"))
            if raw_n is not None:
                noul_val = float(raw_n)
        score_val: float | None = None
        if "score_rubric" in batch.answers:
            sg = batch.answers["score_rubric"]
            if sg.get("score") is not None:
                score_val = float(sg["score"])
        return DecisionResult(
            choice=str(ans["choice"]),
            probabilities=probs,
            confidence=conf,
            raw=batch.raw,
            latency_ms=batch.latency_ms,
            noul=noul_val,
            score=score_val,
            model=batch.model,
        )

    def close(self) -> None:
        self._poster.close()


class SubQSnapClient(SystemOneClient):
    """Client for Subquadratic's SubQ Snap (`POST https://api.subq.ai/v1/systemone`)."""

    BASE_URL = "https://api.subq.ai/v1/systemone"
    ENV_VARS = ("SUBQ_API_KEY",)
    KEY_FILE_ENV = "SUBQ_KEY_FILE"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        key_file: Path | str | None = None,
        model: str = "subq-snap-1.3",
        timeout: float = 45.0,
    ) -> None:
        super().__init__(api_key, key_file=key_file, model=model, timeout=timeout)


class TypeSafeJevClient(SystemOneClient):
    """Client for TypeSafe AI's Jev (`POST https://api.typesafe.ai/v1/systemone`)."""

    BASE_URL = "https://api.typesafe.ai/v1/systemone"
    ENV_VARS = ("TYPESAFE_API_KEY", "JEV_API_KEY")
    KEY_FILE_ENV = "TYPESAFE_KEY_FILE"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        key_file: Path | str | None = None,
        model: str = "jev-latest",
        timeout: float = 45.0,
    ) -> None:
        super().__init__(api_key, key_file=key_file, model=model, timeout=timeout)


class ContrastiveLMClient(SystemOneClient):
    """Client for CLM-8B (`Contrastive-LM/CLM-v0.1-8B`) behind a self-hosted `clm-serve`.

    CLM has no hosted API: point `CLM_BASE_URL` at a `clm-serve` instance (default port 8700).
    `CLM_API_KEY` is optional and only needed when the server was started with one.
    """

    BASE_URL = "http://127.0.0.1:8700/v1/systemone"
    ENV_VARS = ("CLM_API_KEY",)
    KEY_FILE_ENV = "CLM_KEY_FILE"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str = "clm-latest",
        timeout: float = 120.0,
    ) -> None:
        root = (base_url or os.environ.get("CLM_BASE_URL", "")).strip().rstrip("/")
        if not root:
            raise ValueError("CLM-8B requires CLM_BASE_URL (a running clm-serve)")
        url = root if root.endswith("/v1/systemone") else f"{root}/v1/systemone"
        key = api_key or os.environ.get("CLM_API_KEY", "").strip() or "none"
        super().__init__(key, model=model, base_url=url, timeout=timeout)


class CloudflareClefClient(SystemOneClient):
    """Client for Cloudflare's Clef decision models on Workers AI.

    `POST https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/cloudflare/{clef|clef-flash}`
    takes the System One body (`model` must be `clef` or `clef-flash`) and returns it wrapped in
    Cloudflare's `{"result": ..., "success": ...}` envelope. Needs `CLOUDFLARE_API_TOKEN`
    (Workers AI read/edit) and `CLOUDFLARE_ACCOUNT_ID`.
    """

    ENV_VARS = ("CLOUDFLARE_API_TOKEN", "CF_API_TOKEN")
    KEY_FILE_ENV = "CLOUDFLARE_API_TOKEN_FILE"
    API_ROOT = "https://api.cloudflare.com/client/v4/accounts"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        account_id: str | None = None,
        key_file: Path | str | None = None,
        model: str = "clef",
        timeout: float = 60.0,
    ) -> None:
        acct = (account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")).strip()
        if not acct:
            raise ValueError("Clef requires CLOUDFLARE_ACCOUNT_ID")
        self._acct_root = f"{self.API_ROOT}/{acct}/ai/run/@cf/cloudflare"
        super().__init__(
            api_key, key_file=key_file, model=model, base_url=f"{self._acct_root}/{model}", timeout=timeout
        )
        self._posters: dict[str, _KeepAliveJSONPoster] = {model: self._poster}

    def _poster_for(self, model: str) -> _KeepAliveJSONPoster:
        if model not in self._posters:
            self._posters[model] = _KeepAliveJSONPoster(
                f"{self._acct_root}/{model}", api_key=self._key, timeout=self.timeout
            )
        return self._posters[model]

    def evaluate(
        self,
        state: str | Mapping[str, Any] | Sequence[Any],
        questions: Mapping[str, Mapping[str, Any]],
        *,
        model: str | None = None,
    ) -> SystemOneBatchResult:
        target_model = model or self.model
        payload = {"model": target_model, "state": state, "questions": {k: dict(v) for k, v in questions.items()}}
        envelope, dt_ms = self._poster_for(target_model).post(payload)
        if not envelope.get("success", True):
            raise RuntimeError(f"Workers AI error: {envelope.get('errors')}")
        raw = envelope.get("result", envelope)
        answers = {str(k): dict(v) for k, v in raw.get("answers", {}).items()}
        usage = {str(k): int(v) for k, v in raw.get("usage", {}).items() if isinstance(v, int | float)}
        return SystemOneBatchResult(
            model=str(raw.get("model", target_model)), answers=answers, latency_ms=dt_ms, usage=usage, raw=raw
        )

    def close(self) -> None:
        for poster in self._posters.values():
            poster.close()


class BasetenSystemOneClient(SystemOneClient):
    """Client for Baseten Decision Models (`POST https://inference.baseten.co/v1/systemone`).

    Supports `decision-models/baseten-joey-2b-latest`, `baseten-elephant-9b-latest`,
    `baseten-mammoth-27b-latest`, `baseten-bison-latest`, and `baseten-groundhog-latest`.
    """

    BASE_URL = "https://inference.baseten.co/v1/systemone"
    ENV_VARS = ("BASETEN_API_KEY",)
    KEY_FILE_ENV = "BASETEN_KEY_FILE"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        key_file: Path | str | None = None,
        model: str = "decision-models/baseten-mammoth-27b-latest",
        timeout: float = 45.0,
    ) -> None:
        super().__init__(api_key, key_file=key_file, model=model, timeout=timeout)


class BasetenClient:
    """Client for Baseten OpenAI-compatible LLM APIs (`https://inference.baseten.co/v1`).

    Used both to generate synthetic off-policy trajectories (E3) and to benchmark traditional
    chain-of-thought LLMs (`openai/gpt-oss-120b`, `deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`)
    against zero-token `/v1/systemone` decision models and looped CLMs.
    """

    BASE_URL = "https://inference.baseten.co/v1"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        key_file: Path | str | None = None,
        default_model: str = "openai/gpt-oss-120b",
        timeout: float = 90.0,
    ) -> None:
        self._key = _resolve_api_key(
            api_key,
            env_vars=("BASETEN_API_KEY",),
            key_file=key_file,
            key_file_env="BASETEN_KEY_FILE",
        )
        self.default_model = default_model
        self.timeout = timeout
        self._poster = _KeepAliveJSONPoster(f"{self.BASE_URL}/chat/completions", api_key=self._key, timeout=timeout)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        raw, _ = self._poster.post(payload)
        return str(raw["choices"][0]["message"]["content"])

    def decide_cot(
        self,
        state: str,
        *,
        instructions: str,
        criteria: Mapping[str, str | None],
        noul_instructions: str | None = None,
        model: str | None = None,
        max_tokens: int = 256,
    ) -> DecisionResult:
        """Ask a generative LLM to pick a discrete action + noul probability via JSON output."""
        keys = list(criteria.keys())
        opts_txt = "\n".join(f"- {k}: {v or k}" for k, v in criteria.items())
        noul_line = f'\nAlso estimate `"noul"` in [0.0, 1.0] for: {noul_instructions}' if noul_instructions else ""
        prompt = (
            f"STATE:\n{state}\n\n"
            f"TASK: {instructions}\nOPTIONS:\n{opts_txt}{noul_line}\n\n"
            f'Respond ONLY with compact JSON: {{"choice": "<one of {keys}>", "noul": 0.5, "score": 1.5}}'
        )
        payload = {
            "model": model or self.default_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        raw, dt_ms = self._poster.post(payload)
        msg = raw["choices"][0]["message"]
        text = str(msg.get("content") or msg.get("reasoning_content") or "")
        chosen = keys[0]
        noul_val: float | None = None
        score_val: float | None = None

        m_json = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
        if m_json:
            try:
                parsed = json.loads(m_json.group(0))
                cand = str(parsed.get("choice", ""))
                if cand in criteria:
                    chosen = cand
                if parsed.get("noul") is not None:
                    noul_val = max(0.0, min(1.0, float(parsed["noul"])))
                if parsed.get("score") is not None:
                    score_val = float(parsed["score"])
            except Exception:
                pass
        if chosen not in criteria or (not m_json):
            for k in keys:
                if k in text:
                    chosen = k
                    break

        probs = {k: (0.88 if k == chosen else 0.12 / max(1, len(keys) - 1)) for k in keys}
        return DecisionResult(
            choice=chosen,
            probabilities=probs,
            confidence=0.88,
            raw=raw,
            latency_ms=dt_ms,
            noul=noul_val,
            score=score_val,
            model=model or self.default_model,
        )

    def close(self) -> None:
        self._poster.close()
