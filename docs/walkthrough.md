# 10-minute Walkthrough

This is a quick tour through the harness. Assumes you've already run
`pip install -r requirements.txt`.

## 1. Sanity check

```bash
python scripts/build_example_data.py --out data/mm_reason_v1
python scripts/run_eval.py --config configs/default.yaml --out-dir outputs/dummy --limit 4
cat outputs/dummy/summary.json
```

You should see something like:
```json
{
  "n": 4,
  "overall_acc": 0.5,
  "per_task": {"spatial": 0.5, "counting": 0.0, "compare": 1.0}
}
```

The dummy model picks "A" for every MCQ — so it's right whenever the
gold answer happens to be A.

## 2. Run a real model

```bash
python scripts/run_eval.py \
    --config configs/qwen2_vl_7b.yaml \
    --out-dir outputs/qwen2-vl-7b \
    --resume
```

The `--resume` flag picks up where you left off if the run was killed
mid-way. Predictions are flushed to disk every 50 samples.

## 3. Tweak the parser, re-score

Suppose you change `parse_letter` in `mmreason/eval/parser.py`. Don't
re-run inference — just re-score:

```bash
python scripts/rescore.py \
    --data-root data/mm_reason_v1 \
    --preds outputs/qwen2-vl-7b/predictions.jsonl \
    --out outputs/qwen2-vl-7b-rescored
```

## 4. Compare runs

```bash
python scripts/aggregate_results.py --runs outputs/ --out results/leaderboard.csv
python scripts/plot_results.py --csv results/leaderboard.csv
```

That's pretty much it.

## 5. Macro vs micro accuracy

Use  if your task types are
imbalanced — it averages per-task accuracies rather than per-sample,
so a long counting tail does not drown out smaller types.


## 5. Macro vs micro accuracy

Use `mmreason.eval.metrics.macro_accuracy` if your task types are
imbalanced — it averages per-task accuracies rather than per-sample,
so a long counting tail does not drown out smaller types.
