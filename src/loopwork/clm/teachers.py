"""HTTP clients for decision-model and synthetic-data teachers (SubQ Snap and Baseten).

Stdlib `urllib.request` only so this module works identically inside Halo containers and locally.
Secrets are read from environment variables or a local secret file, never hardcoded or logged.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True, frozen=True)
class DecisionResult:
    choice: str
    probabilities: dict[str, float]
    confidence: float | None
    raw: dict[str, Any]


def _post_json(url: str, payload: Mapping[str, Any], *, api_key: str, timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class SubQSnapClient:
    """Client for SubQ Snap (`POST https://api.subq.ai/v1/systemone`).

    Produces soft probability distributions over discrete choices for (a) distilling into a looped
    Contrastive LM (`soft_teacher_kl_loss`) and (b) benchmarking as a System-1 baseline.
    """

    BASE_URL = "https://api.subq.ai/v1/systemone"

    def __init__(self, api_key: str | None = None, *, model: str = "subq-snap-1.3", timeout: float = 60.0) -> None:
        key = api_key or os.environ.get("SUBQ_API_KEY", "")
        if not key:
            raise ValueError("SUBQ_API_KEY is required for SubQSnapClient")
        self._key = key
        self.model = model
        self.timeout = timeout

    def decide(
        self,
        state: str,
        *,
        instructions: str,
        criteria: Mapping[str, str | None],
        question_id: str = "decision",
    ) -> DecisionResult:
        payload = {
            "model": self.model,
            "state": state,
            "questions": {
                question_id: {"type": "choice", "instructions": instructions, "criteria": dict(criteria)},
            },
        }
        raw = _post_json(self.BASE_URL, payload, api_key=self._key, timeout=self.timeout)
        ans = raw["answers"][question_id]
        probs = {str(k): float(v) for k, v in ans.get("probabilities", {}).items()}
        conf = float(ans["confidence"]) if ans.get("confidence") is not None else None
        return DecisionResult(str(ans["choice"]), probs, conf, raw)


class BasetenClient:
    """Client for Baseten Model APIs (`https://inference.baseten.co/v1`), OpenAI-compatible.

    Used to generate cheap off-policy expert demonstrations (e.g. `openai/gpt-oss-120b` at
    $0.10/$0.50 per 1M tokens) for Finetuning-with-Sampling (E3) and synthetic System-1 datasets.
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
        key = api_key or os.environ.get("BASETEN_API_KEY", "")
        if not key and key_file is not None:
            key = Path(key_file).read_text().strip()
        if not key:
            raise ValueError("BASETEN_API_KEY or key_file is required for BasetenClient")
        self._key = key
        self.default_model = default_model
        self.timeout = timeout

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
        raw = _post_json(f"{self.BASE_URL}/chat/completions", payload, api_key=self._key, timeout=self.timeout)
        return str(raw["choices"][0]["message"]["content"])
