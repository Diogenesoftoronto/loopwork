"""Shared frame sampling and Mistral feature extraction. Each row is one time window."""

from pathlib import Path

import numpy as np
import torch
from common import THREADS, WINDOW, media
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

torch.set_num_threads(THREADS)
cache = str(Path.home() / ".cache/system-zero-clipstral")


def decode_video():
    pixels = np.frombuffer(
        media(["-map", "0:v:0", "-vf", "fps=1,scale=448:252", "-pix_fmt", "rgb24", "-f", "rawvideo"]), dtype=np.uint8
    ).reshape(-1, 252, 448, 3)
    images = [Image.fromarray(img) for img in pixels]
    if not images:
        raise ValueError("Need at least one video frame")
    return pixels, images


def sample(images, row):
    return [images[min(len(images) - 1, int(row["start"]) + i)] for i in range(WINDOW)]


class Clipstral:
    def __init__(self):
        self.model = AutoModel.from_pretrained(
            cache, trust_remote_code=True, dtype=torch.float32, local_files_only=True
        ).eval()
        self.tok = AutoTokenizer.from_pretrained(cache, trust_remote_code=True, local_files_only=True)
        self.proc = AutoImageProcessor.from_pretrained(
            cache, trust_remote_code=True, size=224, use_cv2_resize=False, local_files_only=True
        )

    @torch.inference_mode()
    def encode_text(self, texts):
        a = self.tok(texts, padding=True, return_tensors="pt")
        return self.model.get_text_features(a.input_ids, a.attention_mask).numpy()

    @torch.inference_mode()
    def see(self, imgs, temporal=True):
        x = torch.stack(self.proc(imgs if temporal else [imgs[len(imgs) // 2]])["pixel_values"])
        if temporal:
            return self.model.get_video_features([x]).numpy()[0]
        return self.model.get_image_features(x).numpy()[0]
