"""Plot per-task radar / bar comparisons from a leaderboard CSV."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_bar(df: pd.DataFrame, out: Path) -> None:
    task_cols = [c for c in df.columns if c.startswith("task_")]
    if not task_cols:
        print("no per-task columns in csv")
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.8 / max(len(df), 1)
    x = np.arange(len(task_cols))
    for i, (_, row) in enumerate(df.iterrows()):
        ax.bar(x + i * width, [row[c] for c in task_cols],
               width=width, label=row["model"])
    ax.set_xticks(x + width * (len(df) - 1) / 2)
    ax.set_xticklabels([c.replace("task_", "") for c in task_cols],
                       rotation=20)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--out", type=str, default="results/per_task.png")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plot_bar(df, Path(args.out))


if __name__ == "__main__":
    main()
