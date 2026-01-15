"""Sample data structures for benchmark tasks.

Each item is one question. Images are stored as paths so we don't have
to load everything into memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal


TaskType = Literal[
    "spatial",
    "counting",
    "compare",
    "ordering",
    "causal",
    "math",
    "temporal",   # NEW: temporal ordering / before-after over multi-frame
]


@dataclass
class Sample:
    qid: str
    task_type: TaskType
    question: str
    images: list[str] = field(default_factory=list)
    choices: list[str] | None = None
    answer: str = ""
    rationale: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def is_mcq(self) -> bool:
        return self.choices is not None and len(self.choices) >= 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sample":
        # be lenient about extra/missing keys
        keys = {"qid", "task_type", "question", "images", "choices",
                "answer", "rationale", "meta"}
        clean = {k: v for k, v in d.items() if k in keys}
        clean.setdefault("images", [])
        clean.setdefault("answer", "")
        return cls(**clean)


@dataclass
class Prediction:
    qid: str
    raw: str            # raw model output
    parsed: str = ""    # parsed answer
    correct: bool | None = None
    score: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
