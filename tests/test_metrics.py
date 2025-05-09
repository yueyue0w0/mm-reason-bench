from mmreason.data.types import Sample, Prediction
from mmreason.eval.metrics import macro_accuracy, micro_accuracy, per_task_accuracy


def _ss():
    return [
        Sample(qid="1", task_type="spatial", question="?", answer="A",
               choices=["a","b"]),
        Sample(qid="2", task_type="spatial", question="?", answer="A",
               choices=["a","b"]),
        Sample(qid="3", task_type="counting", question="?", answer="3"),
    ]


def _pp(corrects):
    return [Prediction(qid=str(i+1), raw="", correct=c, score=float(c))
            for i, c in enumerate(corrects)]


def test_macro_vs_micro():
    samples = _ss()
    preds = _pp([1, 0, 1])
    assert micro_accuracy(preds) == 2/3
    pa = per_task_accuracy(samples, preds)
    assert pa == {"spatial": 0.5, "counting": 1.0}
    assert macro_accuracy(samples, preds) == 0.75
