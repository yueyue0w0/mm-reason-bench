import random

from mmreason.data.types import Sample
from mmreason.data.adversarial import shuffle_choices, naive_negate


def _mcq():
    return Sample(qid="q", task_type="spatial", question="Is X left of Y?",
                  choices=["yes", "no", "maybe", "unknown"], answer="A")


def test_shuffle_remaps_answer():
    s = _mcq()
    rng = random.Random(42)
    out = shuffle_choices(s, rng)
    # the answer letter may differ but the answer text must match
    assert out.choices[ord(out.answer) - 65] == "yes"


def test_negate_changes_question():
    s = _mcq()
    out = naive_negate(s)
    assert out.question != s.question
    assert "right" in out.question.lower() or "is not" in out.question.lower()
