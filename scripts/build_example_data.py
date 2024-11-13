"""Build a tiny example dataset for smoke tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


SAMPLES = [
    {
        "qid": "ex_001", "task_type": "spatial",
        "question": "Is the red square on the left of the blue square?",
        "choices": ["Yes", "No"], "answer": "A",
        "draw": [("red", 20, 30), ("blue", 90, 30)],
    },
    {
        "qid": "ex_002", "task_type": "spatial",
        "question": "Is the red square on the left of the blue square?",
        "choices": ["Yes", "No"], "answer": "B",
        "draw": [("blue", 20, 30), ("red", 90, 30)],
    },
    {
        "qid": "ex_003", "task_type": "counting",
        "question": "How many green squares are in the image?",
        "answer": "3",
        "draw": [("green", 20, 30), ("green", 60, 30), ("green", 100, 30)],
    },
    {
        "qid": "ex_004", "task_type": "compare",
        "question": "Which square is larger: red or blue?",
        "choices": ["Red", "Blue", "Same size", "Cannot tell"],
        "answer": "B",
        "draw": [("red", 20, 30, 25), ("blue", 80, 20, 50)],
    },
]


def _draw_sample(spec, out_path: Path) -> None:
    img = Image.new("RGB", (160, 90), (245, 245, 245))
    d = ImageDraw.Draw(img)
    for shape in spec:
        color = shape[0]
        x, y = shape[1], shape[2]
        size = shape[3] if len(shape) > 3 else 30
        d.rectangle([x, y, x + size, y + size], fill=color, outline="black")
    img.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/mm_reason_v1")
    args = ap.parse_args()

    root = Path(args.out)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "splits").mkdir(parents=True, exist_ok=True)

    items = []
    for s in SAMPLES:
        img_path = root / "images" / f"{s['qid']}.png"
        _draw_sample(s["draw"], img_path)
        items.append({
            "qid": s["qid"],
            "task_type": s["task_type"],
            "question": s["question"],
            "images": [f"images/{s['qid']}.png"],
            "choices": s.get("choices"),
            "answer": s["answer"],
        })

    out_jsonl = root / "splits" / "test.jsonl"
    with out_jsonl.open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    (root / "meta.json").write_text(json.dumps(
        {"name": "mm_reason_v1_example", "n_samples": len(items)}, indent=2))
    print(f"wrote {len(items)} samples to {out_jsonl}")


if __name__ == "__main__":
    main()
