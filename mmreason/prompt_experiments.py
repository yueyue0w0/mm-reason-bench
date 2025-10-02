"""Compare multiple prompt templates on the same data + model.

Useful for ablating: chain-of-thought vs direct answer, image-first vs
question-first ordering, etc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .data.types import Sample


@dataclass
class PromptVariant:
    name: str
    render: Callable[[Sample], str]
    description: str = ""


@dataclass
class PromptSweep:
    variants: list[PromptVariant] = field(default_factory=list)

    def add(self, variant: PromptVariant) -> "PromptSweep":
        self.variants.append(variant)
        return self


def _direct(sample: Sample) -> str:
    base = sample.question
    if sample.is_mcq():
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(sample.choices))
        base = f"{base}\n{opts}\nAnswer with the letter only:"
    return base


def _cot(sample: Sample) -> str:
    base = sample.question
    if sample.is_mcq():
        opts = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(sample.choices))
        base = f"{base}\n{opts}\nLet's reason step by step, then end with 'Answer: <letter>'."
    else:
        base = f"{base}\nLet's reason step by step, then end with 'Answer: <number>'."
    return base


def _terse(sample: Sample) -> str:
    if sample.is_mcq():
        opts = " | ".join(f"{chr(65+i)}={c}" for i, c in enumerate(sample.choices))
        return f"Q: {sample.question} [{opts}] -> letter:"
    return f"Q: {sample.question} -> number:"


DEFAULT_SWEEP = (
    PromptSweep()
    .add(PromptVariant("direct", _direct, "minimal — letter only"))
    .add(PromptVariant("cot", _cot, "step-by-step then answer"))
    .add(PromptVariant("terse", _terse, "telegraph style"))
)
