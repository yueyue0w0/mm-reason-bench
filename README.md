# MM-Reason-Bench: A Multimodal Reasoning Benchmark

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)
![Status](https://img.shields.io/badge/status-active-brightgreen)
![Tests](https://github.com/yueyue0w0/mm-reason-bench/actions/workflows/tests.yml/badge.svg)

A lightweight evaluation harness for testing multimodal LLMs on **structured reasoning** tasks — spatial relations, counting, comparison, ordering, causal, and visual math.

The goal isn't another giant benchmark. The goal is a **clean, hackable** harness where you can swap models, add task types, and re-score predictions in minutes, not hours.

## Table of Contents

- [Why another benchmark?](#why-another-benchmark)
- [Task Types](#task-types)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Adding a New Model](#adding-a-new-model)
- [Adding a New Task Type](#adding-a-new-task-type)
- [Dataset Format](#dataset-format)
- [Results](#results)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [License](#license)

## Why another benchmark?

Most VLM benchmarks fall into two camps: (1) huge, opaque, expensive to run; (2) tightly coupled to one model family. When I started running ablations on prompt formats and image preprocessing, neither was easy to modify.

This repo separates the three things that should be separate:

```
data  ──►  model adapter  ──►  scoring
 │              │                 │
 │              │                 └── per-task-type rules (regex, tolerance, MCQ map)
 │              └── thin wrapper around HF / OpenAI / vLLM
 └── jsonl + image folder, no custom loaders required
```

You can mix and match. Re-score old predictions with a new parser without re-running inference. Try a new prompt template across 5 models with one config change.

## Task Types

| Type | What it tests | Format |
|------|---------------|--------|
| `spatial` | left/right/above/below/inside relations | MCQ |
| `counting` | object counting in cluttered scenes | integer |
| `compare` | size, color, attribute comparison | MCQ |
| `ordering` | temporal or spatial ordering | MCQ |
| `causal` | cause/effect inference from a static scene | MCQ |
| `math` | visual arithmetic, geometry | integer/float |

The taxonomy is intentionally small. Adding a new type is one entry in `mmreason/eval/scoring.py` and an optional prompt template in `mmreason/prompts.py`.

## Installation

```bash
git clone https://github.com/yueyue0w0/mm-reason-bench
cd mm-reason-bench
pip install -r requirements.txt
```

For HF backends with FlashAttention, install `flash-attn` separately following [their instructions](https://github.com/Dao-AILab/flash-attention).

## Quick Start

Generate a tiny synthetic dataset (4 samples, drawn with PIL) for smoke-testing:

```bash
python scripts/build_example_data.py --out data/mm_reason_v1
```

Run the dummy model end-to-end:

```bash
python scripts/run_eval.py --config configs/default.yaml --out-dir outputs/dummy
```

Run a real VLM via HuggingFace:

```bash
python scripts/run_eval.py \
    --config configs/llava_1_5_7b.yaml \
    --out-dir outputs/llava-1.5-7b
```

Aggregate multiple runs into a leaderboard:

```bash
python scripts/aggregate_results.py --runs outputs/ --out results/leaderboard.csv
python scripts/plot_results.py --csv results/leaderboard.csv --out results/per_task.png
```

## Adding a New Model

Subclass `BaseVLM`, decorate with `@register("your-name")`:

```python
from mmreason.models import register
from mmreason.models.base import BaseVLM
from mmreason.data.types import Sample


@register("my-vlm")
class MyVLM(BaseVLM):
    def __init__(self, ckpt: str, **kw):
        super().__init__(**kw)
        self.model = load_my_model(ckpt)

    def generate(self, sample: Sample, max_new_tokens: int = 256) -> str:
        return self.model.predict(sample.images, sample.question)
```

Then point a config at it:

```yaml
model:
  name: my-vlm
  kwargs:
    ckpt: /path/to/ckpt.pt
```

That's it — no other files to touch.

## Adding a New Task Type

1. Add the type literal to `TaskType` in `mmreason/data/types.py`.
2. Add a scoring branch in `mmreason/eval/scoring.py:score_sample`.
3. (Optional) Add a prompt template in `mmreason/prompts.py`.

The `score_sample` function dispatches on `sample.task_type`, so unknown types fall through to the generic substring matcher. This means you can prototype a new type by just labeling data and running the harness — improve the scorer later.

## Dataset Format

A benchmark lives in a single directory:

```
data/<bench-name>/
  meta.json              # {name, n_samples, version, ...}
  images/                # all images, referenced by relative path
  splits/
    test.jsonl           # one sample per line
    dev.jsonl            # optional
```

Each line in `*.jsonl`:

```json
{
  "qid": "spatial_0001",
  "task_type": "spatial",
  "question": "Is the cat to the left of the dog?",
  "images": ["images/spatial_0001.png"],
  "choices": ["Yes", "No"],
  "answer": "A"
}
```

For free-form numeric answers, omit `choices` and put the integer/float as a string in `answer`. For yes/no, omit `choices` and use `"yes"` / `"no"`.

## Results

> ⚠️ Numbers below are illustrative — run on a 200-sample internal split. They will move as we expand the benchmark.

| Model | Overall | Spatial | Counting | Compare | Ordering | Causal | Math |
|-------|--------:|--------:|---------:|--------:|---------:|-------:|-----:|
| LLaVA-1.5-7B | 0.412 | 0.51 | 0.28 | 0.55 | 0.39 | 0.42 | 0.32 |
| LLaVA-1.6-13B | 0.487 | 0.58 | 0.34 | 0.62 | 0.45 | 0.49 | 0.45 |
| Qwen2-VL-7B | 0.583 | 0.66 | 0.49 | 0.68 | 0.54 | 0.58 | 0.56 |
| InternVL2-8B | 0.601 | 0.69 | 0.51 | 0.71 | 0.55 | 0.60 | 0.55 |
| GPT-4o-mini | 0.642 | 0.73 | 0.56 | 0.74 | 0.61 | 0.65 | 0.57 |

Counting is consistently the hardest — most open VLMs over-count by 1-2 in cluttered scenes.



## Supported Backends

| Backend | Class | Notes |
|---------|-------|-------|
| `dummy` | `DummyModel` | Picks A. Pipeline smoke test. |
| `hf` | `HFVLM` | HuggingFace `AutoProcessor` + `AutoModelForVision2Seq` |
| `openai` | `OpenAIChatVLM` | Any OpenAI-compatible endpoint (OpenAI, vLLM, Together, …) |
| `ollama` | `OllamaVLM` | Local Ollama daemon — no extra Python deps |



## Prompt Ablations

We provide a small prompt-sweep harness so you can compare prompt
formulations cleanly:

```bash
python scripts/compare_prompts.py \
    --config configs/qwen2_vl_7b.yaml \
    --data-root data/mm_reason_v1 \
    --out-dir outputs/sweep
```

The default sweep (`mmreason.prompt_experiments.DEFAULT_SWEEP`) compares:
direct (letter only), CoT (think then answer), and terse (telegraph).
Add your own `PromptVariant` to the sweep without touching the runner.

## Roadmap

- [x] Core scoring + runner
- [x] HF + OpenAI-compatible backends
- [x] Aggregator and bar-plot script
- [x] Re-score mode (no inference needed)
- [x] Adversarial / counterfactual subset
- [x] Per-sample confidence calibration (lightweight)
- [ ] Multi-image (≥3) sample support across all backends

## Citation

If you find this useful in academic work, please cite:

```bibtex
@misc{mmreasonbench,
  author = {Lung, Dean},
  title  = {MM-Reason-Bench: A Multimodal Reasoning Benchmark},
  year   = {2025},
  url    = {https://github.com/yueyue0w0/mm-reason-bench}
}
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
