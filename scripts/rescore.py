"""Re-score an existing predictions.jsonl without re-running inference.

Useful when you change the parser or scoring rules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mmreason.data.loader import BenchmarkSplit
from mmreason.data.types import Prediction
from mmreason.eval.scoring import score_sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", required=True,
                    help="path to predictions.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples = {s.qid: s for s in BenchmarkSplit(args.data_root, args.split)}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = 0
    correct = 0
    by_type: dict[str, list[float]] = {}
    new_preds = []
    with open(args.preds, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            pred = Prediction(qid=d["qid"], raw=d.get("raw", ""))
            sample = samples.get(pred.qid)
            if sample is None:
                continue
            score_sample(sample, pred)
            new_preds.append(pred.to_dict())
            n += 1
            correct += int(pred.correct or 0)
            by_type.setdefault(sample.task_type, []).append(pred.score or 0.0)

    with (out_dir / "predictions.jsonl").open("w") as f:
        for p in new_preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = {
        "n": n,
        "overall_acc": correct / max(n, 1),
        "per_task": {k: sum(v) / len(v) for k, v in by_type.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
