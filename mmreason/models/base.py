"""Base class for all VLM models in the benchmark."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..data.types import Sample


class BaseVLM(ABC):
    """Adapter interface. Each backend implements `generate`."""

    name: str = "base"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    @abstractmethod
    def generate(self, sample: Sample, max_new_tokens: int = 256) -> str:
        """Run inference on a single sample, return raw model output."""

    def batch_generate(self, samples: list[Sample],
                       max_new_tokens: int = 256) -> list[str]:
        # default: just loop. Override for actual batching.
        return [self.generate(s, max_new_tokens=max_new_tokens) for s in samples]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
