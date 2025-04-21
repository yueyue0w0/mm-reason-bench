"""HuggingFace transformers backend.

Supports any model loadable through `AutoProcessor` + `AutoModelForCausalLM` /
`AutoModelForVision2Seq`. Tested with LLaVA-1.5/1.6, Qwen2-VL, InternVL2.
"""
from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from . import register
from .base import BaseVLM
from ..data.types import Sample


def _open_images(paths: list[str]) -> list[Image.Image]:
    return [Image.open(p).convert("RGB") for p in paths]


@register("hf")
class HFVLM(BaseVLM):
    """Generic HuggingFace VLM wrapper."""

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        trust_remote_code: bool = True,
        prompt_template: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        from transformers import AutoProcessor, AutoModelForVision2Seq

        torch_dtype = getattr(torch, dtype)
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=trust_remote_code)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        ).eval()
        self.prompt_template = prompt_template or "{question}"

    def _format_prompt(self, sample: Sample) -> str:
        prompt = self.prompt_template.format(question=sample.question)
        if sample.is_mcq():
            opts = "\n".join(
                f"{chr(65 + i)}. {c}" for i, c in enumerate(sample.choices))
            prompt = f"{prompt}\n{opts}\nAnswer:"
        return prompt

    @torch.inference_mode()
    def generate(self, sample: Sample, max_new_tokens: int = 256) -> str:
        images = _open_images(sample.images) if sample.images else None
        prompt = self._format_prompt(sample)

        kw = {"text": prompt, "return_tensors": "pt"}
        if images is not None:
            kw["images"] = images
        inputs = self.processor(**kw).to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        # strip the prompt tokens
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()
