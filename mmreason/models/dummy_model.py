"""Sanity-check model that returns the first choice (or 'A')."""
from __future__ import annotations

from . import register
from .base import BaseVLM
from ..data.types import Sample


@register("dummy")
class DummyModel(BaseVLM):
    """Always picks the first multiple-choice option, for pipeline testing."""

    def generate(self, sample: Sample, max_new_tokens: int = 256) -> str:
        if sample.is_mcq():
            return f"The answer is {sample.choices[0]}."
        return "0"
