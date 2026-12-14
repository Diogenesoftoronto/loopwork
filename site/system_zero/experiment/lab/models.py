"""Cache the exact public checkpoints. The player itself never imports this module."""

import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

HOME = Path.home() / ".cache"
CLIP = HOME / "system-zero-clipstral"
AUX = HOME / "zero-lab"
ASR = ("Systran/faster-whisper-base.en", "3d3d5dee26484f91867d81cb899cfcf72b96be6c")
QWEN = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
MISTRAL = ("mistralai/Mistral-Multimodal-Embed-1B", "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff")
ONNX = [
    (
        "onnx-community/depth-anything-v2-small",
        "4472b7362082ad9968fee890ca0f1e5aca36b93d",
        "onnx/model.onnx",
        "depth.onnx",
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
    (
        "aaatmy/uvr-mdx-net-onnx",
        "1d1cf7c799e578a6ba1167c6ecbb010fe4c92649",
        "UVR-MDX-NET-Voc_FT.onnx",
        "UVR-MDX-NET-Voc_FT.onnx",
        "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
    ),
]


def local(model):
    return str(Path(hf_hub_download(model[0], "config.json", revision=model[1], local_files_only=True)).parent)


def verify(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if expected != actual:
        raise ValueError(f"Unexpected checkpoint hash for {path}: {actual}")


if __name__ == "__main__":
    for model, files in [
        (ASR, ["model.bin", "config.json", "vocabulary.txt", "tokenizer.json"]),
        (
            QWEN,
            [
                "model.safetensors",
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
            ],
        ),
    ]:
        try:
            complete = all((Path(local(model)) / name).is_file() for name in files)
        except FileNotFoundError:
            complete = False
        if not complete:
            snapshot_download(model[0], revision=model[1], allow_patterns=files)
        print(model[0], local(model))
    for name, digest in {
        "config.json": "f8306d1cbdb96398bb60968cc9077f50b6b398c1a3d8c4812493248249b6fe65",
        "configuration_mistral_contrastive.py": "1e66800303b96941504458cb4704c9e658d7d9439795ae58810c538206d4b5b5",
        "image_processing_mistral_contrastive.py": "a0a3f9da6d57882ee85efdec879272e693d066b1a715d577bdfa0ada270e5098",
        "image_transforms.py": "b1c0e9097bd99bc61200b321c97d3154fb962a88f34d7a4f5a7028ef0230fd45",
        "model.safetensors": "e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641",
        "modeling_mistral_contrastive.py": "bfffb4d59837780fb2ba188c673549ba1bffa16d583c9e9a8692fd2d233457fe",
        "preprocessor_config.json": "045023a7b8ed56ffe6d284223e0fcaf8920076e4d4157f588fb154d8d6c24ab4",
        "processing_mistral_contrastive.py": "1cff7ac300e0499c9448411250bb31faf490aa928a900d37d9cc49a649f2f93e",
        "processor_config.json": "c82c4b5e15919f1aefed51ab8335e4644e115a6145e0679c63867ef996bdc912",
        "special_tokens_map.json": "519458cfd4f17687d907ac4b50d8e2fc7aef5dd3b8e92ff340988b96539264af",
        "tokenizer.json": "4cf03ba7a9f5527b5fb6f948b14d683a17a12e152ff9c7195aef3964b2e98471",
        "tokenizer_config.json": "a55e663ce45dd79e88cf0360c67d6c37735851b3b77b9cb149ee22615e80a98a",
    }.items():
        if not (CLIP / name).is_file():
            hf_hub_download(MISTRAL[0], name, revision=MISTRAL[1], local_dir=CLIP)
        verify(CLIP / name, digest)
    print("Checked Clipstral weights, code and configuration")
    AUX.mkdir(exist_ok=True, parents=True)
    for repo, rev, name, target, digest in ONNX:
        if not (AUX / target).is_file():
            temp = Path(hf_hub_download(repo, name, revision=rev))
            verify(temp, digest)
            shutil.copyfile(temp, AUX / target)
        verify(AUX / target, digest)
        print("Checked", target)
