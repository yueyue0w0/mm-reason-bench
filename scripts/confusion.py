"""Confusion matrix between predicted and gold MCQ letters."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from mmreason.data.loader import BenchmarkSplit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--task-type", default=None,
                    help="filter to one task type")
    args = ap.parse_args()

    samples = {s.qid: s for s in BenchmarkSplit(args.data_root)}

    pairs: Counter = Counter()
    with open(args.preds) as f:
        for line in f:
            d = json.loads(line)
            s = samples.get(d["qid"])
            if not s or not s.is_mcq():
                continue
            if args.task_type and s.task_type != args.task_type:
                continue
            pairs[(s.answer, d.get("parsed", "?") or "?")] += 1

    letters = sorted({a for a, _ in pairs} | {p for _, p in pairs})
    rows = []
    for g in letters:
        row = {"gold": g}
        for p in letters:
            row[p] = pairs.get((g, p), 0)
        rows.append(row)
    print(pd.DataFrame(rows).to_markdown(index=False))


if __name__ == "__main__":
    main()
