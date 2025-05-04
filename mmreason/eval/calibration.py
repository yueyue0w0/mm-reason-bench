"""Per-sample confidence and ECE.

We don't have logits in API mode, so we approximate confidence
from the parser:
  - if parser returns a clean letter -> 1.0
  - if it falls back to text matching -> 0.7
  - if it gives up -> 0.0
This is crude, but useful for pre/post comparisons.
"""
from __future__ import annotations

from typing import Iterable

from ..data.types import Prediction


def assign_confidence(pred: Prediction) -> float:
    raw = pred.raw or ""
    parsed = pred.parsed or ""
    if not parsed:
        return 0.0
    # presence of qualifier hedges -> downweight
    hedges = ("maybe", "probably", "likely", "I think", "perhaps", "not sure")
    if any(h in raw.lower() for h in hedges):
        return 0.5
    return 1.0 if len(parsed) == 1 else 0.7


def expected_calibration_error(preds: Iterable[Prediction],
                               n_bins: int = 10) -> float:
    preds = [p for p in preds if p.score is not None]
    if not preds:
        return 0.0
    confs = [assign_confidence(p) for p in preds]
    correct = [int(p.correct or 0) for p in preds]
    ece = 0.0
    n = len(preds)
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        idx = [j for j in range(n) if lo <= confs[j] < hi or (i == n_bins - 1 and confs[j] == 1.0)]
        if not idx:
            continue
        bin_acc = sum(correct[j] for j in idx) / len(idx)
        bin_conf = sum(confs[j] for j in idx) / len(idx)
        ece += (len(idx) / n) * abs(bin_acc - bin_conf)
    return ece
