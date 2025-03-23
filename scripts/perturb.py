"""Apply adversarial perturbations to a split."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from mmreason.data.loader import BenchmarkSplit, save_jsonl
from mmreason.data.adversarial import shuffle_choices, naive_negate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--mode", choices=["shuffle", "negate", "both"],
                    default="shuffle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = []
    for s in BenchmarkSplit(args.data_root, args.split):
        if args.mode in ("shuffle", "both"):
            out.append(shuffle_choices(s, rng))
        if args.mode in ("negate", "both"):
            out.append(naive_negate(s))
    save_jsonl(out, args.out)
    print(f"wrote {len(out)} perturbed samples to {args.out}")


if __name__ == "__main__":
    main()
