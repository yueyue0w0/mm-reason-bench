#!/usr/bin/env python
"""Run a model against a benchmark split."""
from __future__ import annotations

import argparse
from pathlib import Path

from mmreason import config as cfg_mod
from mmreason.data.loader import BenchmarkSplit
from mmreason.eval import run as run_eval
from mmreason.logging_utils import get_logger
from mmreason.models import build, list_models


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, required=True, help="path to YAML")
    p.add_argument("--model", type=str, default=None,
                   help="override model name from config")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--out-dir", type=str, default="outputs/run")
    p.add_argument("--limit", type=int, default=None,
                   help="cap the number of samples (for debugging)")
    p.add_argument("--resume", action="store_true",
                   help="skip qids already in predictions.jsonl")
    p.add_argument("--list-models", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_models:
        print("\n".join(list_models()))
        return

    cfg = cfg_mod.load(args.config)
    log = get_logger(logfile=Path(args.out_dir) / "run.log")

    model_name = args.model or cfg.model.name
    model_kwargs = dict(cfg.model.get("kwargs", {}))
    log.info("building model %s", model_name)
    model = build(model_name, **model_kwargs)

    data_root = args.data_root or cfg.data.root
    log.info("loading split=%s from %s", args.split, data_root)
    split = BenchmarkSplit(data_root, split=args.split)
    samples = list(split)
    if args.limit:
        samples = samples[: args.limit]
    log.info("running on %d samples", len(samples))

    summary = run_eval(model, samples, out_dir=args.out_dir,
                       max_new_tokens=cfg.eval.get("max_new_tokens", 256),
                       resume=args.resume)
    log.info("done. overall acc = %.4f", summary["overall_acc"])
    for k, v in summary["per_task"].items():
        log.info("  %-12s %.4f", k, v)


if __name__ == "__main__":
    main()
