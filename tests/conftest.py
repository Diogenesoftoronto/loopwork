"""Keep the arena's optional live endpoints out of the local test suite."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def disable_live_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "BASETEN_API_KEY",
        "BASETEN_KEY_FILE",
        "CF_API_TOKEN",
        "CLM_BASE_URL",
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_API_TOKEN_FILE",
        "JEV_API_KEY",
        "SUBQ_API_KEY",
        "SUBQ_KEY_FILE",
        "SYSTEMONE_API_KEY",
        "TYPESAFE_API_KEY",
        "TYPESAFE_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
