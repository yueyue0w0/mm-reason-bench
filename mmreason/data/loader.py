"""JSONL loaders for benchmark data."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator

from .types import Sample


class BenchmarkSplit:
    """Iterable over a split. Lazy — does not materialize until iterated.

    The expected layout is:
      <root>/
        meta.json
        images/
        splits/<split>.jsonl
    """

    def __init__(self, root: str | os.PathLike, split: str = "test"):
        self.root = Path(root)
        self.split = split
        self.path = self.root / "splits" / f"{split}.jsonl"
        if not self.path.exists():
            raise FileNotFoundError(self.path)

    def __iter__(self) -> Iterator[Sample]:
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # rewrite image paths to absolute
                obj["images"] = [str(self.root / p) for p in obj.get("images", [])]
                yield Sample.from_dict(obj)

    def __len__(self) -> int:
        # quick line count
        n = 0
        with self.path.open("rb") as f:
            for _ in f:
                n += 1
        return n


def load_jsonl(path: str | os.PathLike) -> list[Sample]:
    out: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Sample.from_dict(json.loads(line)))
    return out


def save_jsonl(items: Iterable, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for it in items:
            if hasattr(it, "to_dict"):
                it = it.to_dict()
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
