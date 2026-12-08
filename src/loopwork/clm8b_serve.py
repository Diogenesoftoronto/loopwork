"""Serve the real CLM-8B (Contrastive-LM/CLM-v0.1-8B) on Modal for the arena benchmarks.

Two processes share one GPU, exactly as the upstream quickstart runs them:

1. `vllm serve Qwen/Qwen3-8B --runner pooling` on :8090 (the frozen encoder), and
2. `clm-serve` on :8700, which loads the 75 MB contrastive head and answers
   `POST /v1/systemone` in the TypeSafe wire format.

Deploy:   uv run modal deploy src/loopwork/clm8b_serve.py
Then:     CLM_BASE_URL=https://<workspace>--loopwork-clm8b-serve.modal.run \
          CLM_API_KEY=... uv run loopwork arena benchmark --providers clm-8b,...

Requests need `Authorization: Bearer $CLM_API_KEY` (Modal secret `clm-8b-api`).
"""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request

import modal

MOUNT = "/mnt/halo"
VLLM_VERSION = "0.11.0"
CLM_VERSION = "0.1.0"
GPU = "L40S"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", f"contrastive-lm[hf]=={CLM_VERSION}")
    .env({"HF_HOME": f"{MOUNT}/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "VLLM_LOGGING_LEVEL": "WARNING"})
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("loopwork-clm8b")


def _wait_http(url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f"{url} not healthy after {timeout_s:.0f}s")


@app.function(
    image=image,
    gpu=GPU,
    volumes={MOUNT: volume},
    secrets=[modal.Secret.from_name("clm-8b-api")],
    timeout=3600,
    scaledown_window=600,
    min_containers=0,
    max_containers=1,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8700, startup_timeout=1200)
def serve() -> None:
    subprocess.Popen(
        [
            "vllm",
            "serve",
            "Qwen/Qwen3-8B",
            "--served-model-name",
            "qwen3-8b",
            "--runner",
            "pooling",
            "--max-model-len",
            "2048",
            "--gpu-memory-utilization",
            "0.80",
            "--port",
            "8090",
        ]
    )
    _wait_http("http://127.0.0.1:8090/health", 1100)
    env = {**os.environ, "CLM_EMB_URL": "http://127.0.0.1:8090/v1/embeddings", "CLM_EMB_MODEL": "qwen3-8b"}
    subprocess.Popen(["clm-serve", "--host", "0.0.0.0", "--port", "8700", "--no-ui", "--device", "cuda"], env=env)
