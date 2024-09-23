"""Lightweight YAML config loader.

Nothing fancy — just dotted-access for nested dicts so we don't have
to write cfg["model"]["name"] everywhere.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """A dict that also supports attribute access."""

    def __getattr__(self, key: str) -> Any:
        try:
            v = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        if isinstance(v, dict) and not isinstance(v, Config):
            v = Config(v)
            self[key] = v
        return v

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def load(path: str | os.PathLike) -> Config:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _wrap(raw)


def _wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(x) for x in obj]
    return obj


def merge(base: Config, override: dict) -> Config:
    """Recursive override; lists are replaced, not concatenated."""
    out = Config(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(Config(out[k]), v)
        else:
            out[k] = _wrap(v)
    return out
