# Contributing

Thanks for considering a contribution! This project is small and the contribution surface is intentionally narrow.

## What we love

- New model adapters in `mmreason/models/` (HuggingFace, API endpoints, custom)
- New task types with clean scoring rules
- Bug fixes in the parser (it's the trickiest piece)
- Better prompts that don't over-fit one model family

## What we're cautious about

- Adding heavy dependencies — keep the core install lean
- Hard-coding model-specific prompt templates into the runner
- Breaking the JSONL data format — it's deliberately simple

## Workflow

```bash
git clone https://github.com/yueyue0w0/mm-reason-bench
cd mm-reason-bench
pip install -e ".[dev]"
pytest -q
```

Open a PR against `main`. Keep commits focused — one logical change per commit makes review easier.

If you're adding a model adapter, please include at least a smoke test in `tests/` (you can mark it `@pytest.mark.needs_torch` if it requires GPUs).

PRs welcome. Be kind in review.
