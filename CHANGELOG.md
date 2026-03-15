# Changelog

All notable changes to this project are documented here.

## [Unreleased]

## [0.4.0] - 2026-03
### Added
- `temporal` task type for multi-frame reasoning
- Majority-vote ensemble over multiple runs
- Prompt-sweep harness (`mmreason.prompt_experiments`) and CLI

### Fixed
- Unicode smart-quote handling in letter parser


## [0.3.1] - 2025-07
### Added
- Ollama backend (`ollama`) — local Ollama daemon, no extra deps
- vLLM-served Qwen2-VL config preset
- `pad_to_aspect` letterbox helper

### Fixed
- Number parser prefers number near "answer is" / "there are"
- HF backend: only pass `images` kwarg when present (text-only fallback)


## [0.3.0] - 2025-04
### Added
- Adversarial perturbations (`shuffle_choices`, `naive_negate`)
- `--resume` flag for the runner
- Re-score script (`scripts/rescore.py`)
- Confusion matrix script
- 10-minute walkthrough doc

### Fixed
- Tightened letter-extraction regex (no longer matches "I" / "A" inside words)
- Empty-list guard in `make_grid`

## [0.2.0] - 2024-12
### Added
- HuggingFace VLM backend (`hf`)
- OpenAI-compatible API backend (`openai`)
- Per-task prompt templates
- Progress bar (`tqdm`) in runner
- pyproject.toml
- GitHub Actions test workflow

## [0.1.0] - 2024-10
### Added
- Initial scaffolding
- `Sample` / `Prediction` dataclasses
- Dummy model + registry pattern
- Per-task scoring (MCQ, number, yes/no)
- JSONL data loader
