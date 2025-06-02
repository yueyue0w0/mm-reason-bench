"""Model registry for VLMs."""
from __future__ import annotations

from typing import Callable, Type

from .base import BaseVLM


_REGISTRY: dict[str, Type[BaseVLM]] = {}


def register(name: str) -> Callable[[Type[BaseVLM]], Type[BaseVLM]]:
    def deco(cls: Type[BaseVLM]) -> Type[BaseVLM]:
        if name in _REGISTRY:
            raise ValueError(f"model '{name}' already registered")
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def build(name: str, **kwargs) -> BaseVLM:
    if name not in _REGISTRY:
        raise KeyError(
            f"model '{name}' not registered. available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def list_models() -> list[str]:
    return sorted(_REGISTRY)


# trigger registration
from . import dummy_model  # noqa: E402,F401
from . import hf_vlm  # noqa: E402,F401
from . import openai_vlm  # noqa: E402,F401
from . import ollama_vlm  # noqa: E402,F401
