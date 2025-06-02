"""Ollama backend — talk to a locally-hosted multimodal model."""
from __future__ import annotations

import base64
import json
from io import BytesIO
from typing import Any

import urllib.request

from PIL import Image

from . import register
from .base import BaseVLM
from ..data.types import Sample
from ..data.image import load_image, resize_long_side


def _img_b64(path: str, max_side: int = 1024) -> str:
    img = resize_long_side(load_image(path), max_side=max_side)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@register("ollama")
class OllamaVLM(BaseVLM):
    def __init__(
        self,
        model: str = "llava:7b",
        host: str = "http://localhost:11434",
        max_image_side: int = 1024,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._model = model
        self._host = host.rstrip("/")
        self.max_image_side = max_image_side

    def generate(self, sample: Sample, max_new_tokens: int = 256) -> str:
        body = {
            "model": self._model,
            "prompt": sample.question,
            "images": [_img_b64(p, self.max_image_side) for p in sample.images],
            "stream": False,
            "options": {"num_predict": max_new_tokens},
        }
        req = urllib.request.Request(
            f"{self._host}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "").strip()
