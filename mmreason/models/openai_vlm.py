"""OpenAI-compatible API backend (works with vLLM, Together, OpenAI itself, etc.)."""
from __future__ import annotations

import base64
import os
import time
from io import BytesIO
from typing import Any

from PIL import Image

from . import register
from .base import BaseVLM
from ..data.types import Sample
from ..data.image import load_image, resize_long_side
from ..prompts import render as render_prompt


def _img_to_data_url(path: str, max_side: int = 1024) -> str:
    img = resize_long_side(load_image(path), max_side=max_side)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@register("openai")
class OpenAIChatVLM(BaseVLM):
    """Talk to any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_retries: int = 4,
        retry_backoff: float = 2.0,
        temperature: float = 0.0,
        max_image_side: int = 1024,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "install the openai package to use the openai backend\n"
                "  pip install openai") from e

        self._model = model
        self._client = OpenAI(
            base_url=base_url,
            api_key=os.environ.get(api_key_env, "EMPTY"),
        )
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.temperature = temperature
        self.max_image_side = max_image_side

    def _build_messages(self, sample: Sample) -> list[dict]:
        text = render_prompt(sample)
        content: list[dict] = [{"type": "text", "text": text}]
        for p in sample.images:
            content.append({
                "type": "image_url",
                "image_url": {"url": _img_to_data_url(
                    p, max_side=self.max_image_side)},
            })
        return [{"role": "user", "content": content}]

    def generate(self, sample: Sample, max_new_tokens: int = 256) -> str:
        msgs = self._build_messages(sample)
        last_err: Exception | None = None
        # honor 429 retry-after if surfaced
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=msgs,
                    max_tokens=max_new_tokens,
                    temperature=self.temperature,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:  # noqa: BLE001 — retry on anything
                last_err = e
                wait = self.retry_backoff ** attempt
                time.sleep(wait)
        raise RuntimeError(f"openai backend gave up: {last_err}")
