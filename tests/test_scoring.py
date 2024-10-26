"""Test scoring on synthetic data."""
from mmreason.data.types import Sample, Prediction
from mmreason.eval.scoring import score_sample


def _mcq(answer="A"):
    return Sample(
        qid="t1", task_type="spatial",
        question="?", choices=["cat", "dog", "bird", "fish"],
        answer=answer,
    )


def test_mcq_correct():
    s = _mcq("A")
    p = Prediction(qid="t1", raw="The answer is A.")
    score_sample(s, p)
    assert p.correct is True
    assert p.score == 1.0


def test_mcq_wrong():
    s = _mcq("A")
    p = Prediction(qid="t1", raw="The answer is B.")
    score_sample(s, p)
    assert p.correct is False


def test_counting():
    s = Sample(qid="c1", task_type="counting",
               question="how many?", answer="3")
    p = Prediction(qid="c1", raw="There are 3 dogs.")
    score_sample(s, p)
    assert p.correct is True
