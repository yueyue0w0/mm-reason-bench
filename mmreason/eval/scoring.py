"""Scoring functions per task type."""
from __future__ import annotations

import math
from typing import Optional, Tuple

from ..data.types import Sample, Prediction
from .parser import parse_letter, parse_number, parse_yes_no, parse_choice_text


def _index_of_choice(answer: str, choices: list[str]) -> Optional[int]:
    """Find which choice index the answer string corresponds to."""
    if len(answer) == 1 and answer.isalpha():
        idx = ord(answer.upper()) - 65
        if 0 <= idx < len(choices):
            return idx
    for i, c in enumerate(choices):
        if answer.strip().lower() == c.strip().lower():
            return i
    return None


def score_mcq(sample: Sample, pred: Prediction) -> tuple[bool, float]:
    letter = parse_letter(pred.raw, num_options=len(sample.choices or []))
    if letter is None:
        # fallback — model wrote the choice text instead of the letter
        letter = parse_choice_text(pred.raw, sample.choices or [])
    pred.parsed = letter or ""
    gold_idx = _index_of_choice(sample.answer, sample.choices or [])
    if letter is None or gold_idx is None:
        return False, 0.0
    pred_idx = ord(letter) - 65
    correct = pred_idx == gold_idx
    return correct, float(correct)


def score_number(sample: Sample, pred: Prediction,
                 tol: float = 1e-3) -> tuple[bool, float]:
    n = parse_number(pred.raw)
    pred.parsed = "" if n is None else str(n)
    try:
        gold = float(sample.answer)
    except (TypeError, ValueError):
        return False, 0.0
    if n is None:
        return False, 0.0
    correct = math.isclose(n, gold, rel_tol=tol, abs_tol=tol)
    return correct, float(correct)


def score_yesno(sample: Sample, pred: Prediction) -> tuple[bool, float]:
    yn = parse_yes_no(pred.raw)
    pred.parsed = yn or ""
    if yn is None:
        return False, 0.0
    correct = yn == sample.answer.strip().lower()
    return correct, float(correct)


def score_sample(sample: Sample, pred: Prediction) -> Prediction:
    if sample.is_mcq():
        ok, s = score_mcq(sample, pred)
    elif sample.task_type in ("counting", "math"):
        ok, s = score_number(sample, pred)
    else:
        # fallback: check if answer string appears in output
        ok = sample.answer.strip().lower() in pred.raw.lower()
        s = float(ok)
        pred.parsed = sample.answer if ok else ""
    pred.correct = ok
    pred.score = s
    return pred
