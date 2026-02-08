from mmreason.data.types import Prediction
from mmreason.eval.ensemble import majority_vote


def test_majority_simple():
    runs = [
        [Prediction(qid="1", raw="A", parsed="A"),
         Prediction(qid="2", raw="B", parsed="B")],
        [Prediction(qid="1", raw="A", parsed="A"),
         Prediction(qid="2", raw="C", parsed="C")],
        [Prediction(qid="1", raw="B", parsed="B"),
         Prediction(qid="2", raw="C", parsed="C")],
    ]
    out = {p.qid: p.parsed for p in majority_vote(runs)}
    assert out == {"1": "A", "2": "C"}
