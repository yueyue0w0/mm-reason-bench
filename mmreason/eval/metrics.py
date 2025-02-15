"""Aggregate metrics computed from per-sample predictions."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from ..data.types import Sample, Prediction


def per_task_accuracy(samples: Iterable[Sample],
                      preds: Iterable[Prediction]) -> dict[str, float]:
    by_type: dict[str, list[float]] = defaultdict(list)
    for s, p in zip(samples, preds):
        by_type[s.task_type].append(float(p.correct or 0))
    return {k: sum(v) / len(v) for k, v in by_type.items() if v}


def macro_accuracy(samples: Iterable[Sample],
                   preds: Iterable[Prediction]) -> float:
    """Mean of per-task accuracies — robust to imbalanced task counts."""
    pa = per_task_accuracy(list(samples), list(preds))
    if not pa:
        return 0.0
    return sum(pa.values()) / len(pa)


def micro_accuracy(preds: Iterable[Prediction]) -> float:
    preds = list(preds)
    if not preds:
        return 0.0
    return sum(int(p.correct or 0) for p in preds) / len(preds)
