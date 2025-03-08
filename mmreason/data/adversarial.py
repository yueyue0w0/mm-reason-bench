"""Adversarial / counterfactual sample generation.

For MCQ samples, we can perturb the question wording to test
robustness — e.g., negation, paraphrasing, or shuffling choice order.
"""
from __future__ import annotations

import random
from copy import deepcopy

from .types import Sample


def shuffle_choices(sample: Sample, rng: random.Random | None = None) -> Sample:
    if not sample.is_mcq():
        return sample
    rng = rng or random.Random(0)
    s = deepcopy(sample)
    n = len(s.choices)
    perm = list(range(n))
    rng.shuffle(perm)
    s.choices = [sample.choices[i] for i in perm]
    # remap answer letter
    if len(s.answer) == 1 and s.answer.isalpha():
        old_idx = ord(s.answer.upper()) - 65
        new_idx = perm.index(old_idx)
        s.answer = chr(65 + new_idx)
    s.qid = f"{sample.qid}_shuf"
    s.meta = {**s.meta, "adversarial": "shuffle_choices"}
    return s


_NEGATIONS = {
    "is": "is not", "are": "are not",
    "left": "right", "right": "left",
    "above": "below", "below": "above",
    "more": "less", "less": "more",
}


def naive_negate(sample: Sample) -> Sample:
    """Flip a few common words. Crude — meant for sanity checks only."""
    s = deepcopy(sample)
    words = s.question.split()
    out = []
    flipped = False
    for w in words:
        wl = w.lower().strip(".,?!")
        if wl in _NEGATIONS and not flipped:
            replacement = _NEGATIONS[wl]
            # preserve case naively
            if w[0].isupper():
                replacement = replacement.capitalize()
            out.append(w.replace(wl, replacement, 1) if w.lower() == wl
                       else replacement)
            flipped = True
        else:
            out.append(w)
    s.question = " ".join(out)
    s.qid = f"{sample.qid}_neg"
    s.meta = {**s.meta, "adversarial": "negate", "expected_flip": flipped}
    # Note: we DON'T flip the gold answer — the meaning may not
    # actually invert. Leave it to the user to relabel.
    return s
