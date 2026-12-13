"""Model loading shared by every backend (Modal, Baseten, a bare GPU box)."""

from __future__ import annotations

from typing import Any

MINI_ID = "thinkingmachines/Inkling-2-Mini"


def load_mini(
    model_id: str = MINI_ID, *, local_files_only: bool = False, revision: str | None = None
) -> tuple[Any, Any]:
    """Inkling-2-Mini in bf16 on one GPU. `from_pretrained` dequantizes the NVFP4/MXFP8 experts,
    so this is the 52.8 GB model Halo trains at EP1 (fits an H100 80GB for inference)."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    path = snapshot_download(
        model_id,
        local_files_only=local_files_only,
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.tiktoken"],
        max_workers=16,
    )
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    return model, tok
