"""Aggregate predictions across runs into a comparison report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def collect(runs_dir: str) -> pd.DataFrame:
    rows = []
    for sub in sorted(Path(runs_dir).iterdir()):
        summary = sub / "summary.json"
        if not summary.exists():
            continue
        s = json.loads(summary.read_text())
        row = {"run": sub.name, "model": s.get("model", "?"),
               "n": s.get("n", 0), "overall": s.get("overall_acc", 0.0)}
        for k, v in (s.get("per_task") or {}).items():
            row[f"task_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=str, required=True)
    ap.add_argument("--out", type=str, default="results/leaderboard.csv")
    args = ap.parse_args()

    df = collect(args.runs)
    if df.empty:
        print("no runs found")
        return

    df = df.sort_values("overall", ascending=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # also print a tidy markdown table
    print(df.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
