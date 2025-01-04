"""Main evaluation runner."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

from ..data.types import Sample, Prediction
from ..models.base import BaseVLM
from .scoring import score_sample
from .resume import already_done


def _summary(preds: list[Prediction], samples: list[Sample]) -> dict:
    by_type: dict[str, list[float]] = {}
    for s, p in zip(samples, preds):
        by_type.setdefault(s.task_type, []).append(p.score or 0.0)
    overall = sum(p.score or 0.0 for p in preds) / max(len(preds), 1)
    return {
        "n": len(preds),
        "overall_acc": overall,
        "per_task": {k: sum(v) / len(v) for k, v in by_type.items()},
    }


def run(
    model: BaseVLM,
    samples: Iterable[Sample],
    out_dir: str | Path,
    max_new_tokens: int = 256,
    save_every: int = 50,
    resume: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"

    samples = list(samples)
    skip = already_done(preds_path) if resume else set()
    if skip:
        samples = [s for s in samples if s.qid not in skip]
    preds: list[Prediction] = []
    t0 = time.time()

    mode = "a" if resume and preds_path.exists() else "w"
    with preds_path.open(mode, encoding="utf-8") as f:
        for i, s in enumerate(tqdm(samples, desc="eval", unit="samp")):
            raw = model.generate(s, max_new_tokens=max_new_tokens)
            pred = Prediction(qid=s.qid, raw=raw)
            score_sample(s, pred)
            preds.append(pred)
            f.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")
            if (i + 1) % save_every == 0:
                f.flush()

    summary = _summary(preds, samples)
    summary["elapsed_sec"] = time.time() - t0
    summary["model"] = model.name
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
