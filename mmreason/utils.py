"""Tiny helpers shared across modules."""
from __future__ import annotations


def get_device(prefer: str = "auto") -> str:
    if prefer != "auto":
        return prefer
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def truncate_repr(obj, max_len: int = 80) -> str:
    s = repr(obj)
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."
