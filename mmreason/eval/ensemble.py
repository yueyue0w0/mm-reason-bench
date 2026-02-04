"""Combine predictions from multiple runs into a single ensemble pred.

Useful for self-consistency: run the same model 5x with temperature>0
and take the majority answer.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

from ..data.types import Prediction


def majority_vote(preds: Iterable[Iterable[Prediction]]) -> list[Prediction]:
    """Each input is a list of predictions for the same set of qids."""
    runs = [list(r) for r in preds]
    if not runs:
        return []
    by_qid: dict[str, list[Prediction]] = {}
    for run in runs:
        for p in run:
            by_qid.setdefault(p.qid, []).append(p)

    out = []
    for qid, ps in by_qid.items():
        votes = Counter(p.parsed for p in ps if p.parsed)
        if not votes:
            out.append(Prediction(qid=qid, raw="", parsed=""))
            continue
        winner, _ = votes.most_common(1)[0]
        # the raw is whatever first run gave; keeps it grep-able
        first_raw = next((p.raw for p in ps if p.parsed == winner), "")
        out.append(Prediction(qid=qid, raw=first_raw, parsed=winner,
                              meta={"vote_n": votes[winner],
                                    "vote_total": sum(votes.values())}))
    return out
