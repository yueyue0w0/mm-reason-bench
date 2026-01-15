"""Prompt templates per task type.

Keep the wording generic so it works across model families.
"""
from __future__ import annotations

from ..data.types import Sample


_BASE = {
    "spatial": (
        "Look at the image and answer the question about spatial relations. "
        "Be concise.\nQuestion: {question}"
    ),
    "counting": (
        "How many of the requested object are in the image? "
        "Reply with a single integer.\nQuestion: {question}"
    ),
    "compare": (
        "Compare the items as asked. Reply briefly.\nQuestion: {question}"
    ),
    "ordering": (
        "Determine the correct ordering. "
        "If multiple choices are given, output the letter only.\n"
        "Question: {question}"
    ),
    "causal": (
        "Reason about cause and effect from the image and answer.\n"
        "Question: {question}"
    ),
    "math": (
        "Solve the visual math problem. Show the final number after 'Answer:'.\n"
        "Question: {question}"
    ),
    "temporal": (
        "The frames are shown in order. Reason about temporal relationships.\n"
        "Question: {question}"
    ),
}


def render(sample: Sample, style: str = "base") -> str:
    if style != "base":
        raise NotImplementedError(f"unknown style: {style}")
    body = _BASE.get(sample.task_type,
                     "Answer the following question.\nQuestion: {question}")
    text = body.format(question=sample.question)
    if sample.is_mcq():
        opts = "\n".join(
            f"{chr(65 + i)}. {c}" for i, c in enumerate(sample.choices))
        text = f"{text}\nOptions:\n{opts}\nAnswer with the letter only."
    return text
