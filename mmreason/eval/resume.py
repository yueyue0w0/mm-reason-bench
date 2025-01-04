"""Resume support: skip qids already present in predictions.jsonl."""
from __future__ import annotations

import json
from pathlib import Path


def already_done(preds_path: str | Path) -> set[str]:
    p = Path(preds_path)
    if not p.exists():
        return set()
    done = set()
    with p.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["qid"])
            except Exception:
                continue
    return done
