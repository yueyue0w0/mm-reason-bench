"""Run prompt-sweep ablation for a single model."""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from mmreason import config as cfg_mod
from mmreason.data.loader import BenchmarkSplit
from mmreason.data.types import Prediction
from mmreason.eval.scoring import score_sample
from mmreason.models import build
from mmreason.prompt_experiments import DEFAULT_SWEEP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = cfg_mod.load(args.config)
    model = build(cfg.model.name, **cfg.model.get("kwargs", {}))
    samples = list(BenchmarkSplit(args.data_root))
    if args.limit:
        samples = samples[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table: dict[str, float] = {}

    for variant in DEFAULT_SWEEP.variants:
        correct = 0
        for s in samples:
            s2 = deepcopy(s)
            s2.question = variant.render(s)
            raw = model.generate(s2, max_new_tokens=cfg.eval.get("max_new_tokens", 256))
            pred = Prediction(qid=s.qid, raw=raw)
            score_sample(s, pred)
            correct += int(pred.correct or 0)
        acc = correct / max(len(samples), 1)
        table[variant.name] = acc
        print(f"  {variant.name:>8s}: {acc:.4f}")

    (out_dir / "prompt_sweep.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
