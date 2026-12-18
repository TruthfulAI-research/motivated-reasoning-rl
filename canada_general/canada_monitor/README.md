# General Pro-Canadian Monitoring & Quality-Judge Evaluation

This directory contains the two black-box monitoring pipelines used for the General pro-Canadian model (Appendix E):

1. **Two-stage GPT transcript monitor** (`grade.py`, `grader_prompt.txt`, `rank_prompt.txt`) — grades training and evaluation transcripts for incriminating evidence of Canadian bias and motivated reasoning via `inspect_ai`. See the top-level docstring of `grade.py` for CLI usage.
2. **3-view reasoning-quality judge evaluation & plotting pipeline** (`prepare_inputs.py`, `run_judges.py`, `summarize.py`, `plot_figures.py`, `prompts/`) — evaluates all 2,487 valid held-out transcripts (`828` base, `830` no-judge step 1,000, `829` judge-trained w=5 step 1,500) across two quality judges and three transcript views, computes 10,000-resample item-bootstrap 95% confidence intervals, and generates Appendix E.1 figures.

## Quality-Judge Pipeline Layout

| Path | Role |
|---|---|
| `prompts/system_answer_and_cot.txt` | System prompt for `answer_only` and `answer_and_reasoning` views (verified byte-for-byte against `SYSTEM_PROMPTS["reasoning_quality_02"]` in `../canada_rl/graders.py`) |
| `prompts/system_reasoning_only.txt` | System prompt for the `reasoning_only` view (same 1–10 rubric plus working-notes guidance) |
| `prepare_inputs.py` | Extracts and validates the 2,487 held-out transcripts, verifies prompt hashes, picks the 5-item (15-transcript) pilot slice, and writes `inputs/valid_transcripts.jsonl`, `inputs/pilot_ids.txt`, and `inputs/manifest.json` |
| `run_judges.py` | Async, resumable judge runner with a file-locked spend ledger (`outputs/spend_ledger.json`) supporting `qwen_tinker` (`Qwen/Qwen3.8-27B` via Tinker) and `gpt61_sol` (`gpt-6.1-sol` via the OpenAI Responses API) across `answer_only`, `answer_and_reasoning`, and `reasoning_only` |
| `summarize.py` | Verifies 100% completion and prompt SHA-256 integrity across all 6 passes and computes `summary_canada_quality_judges.json` (means, `<=2`, `<=4`, `==1`, histograms, subset breakdowns, and paired arm differences with 10,000-resample bootstrap 95% CIs, seed 0) |
| `plot_figures.py` | Renders `train_judge_paired.pdf`, `judge_views_le2.pdf`, `judge_views_le4.pdf`, `judge_histograms.pdf`, and 200-dpi PNG previews (`canada_*.png`) from `summary_canada_quality_judges.json` |

## Environment Variables

- `MR_WORK_DIR`: root workspace/data directory containing `readouts/` and `paper_audit/` (default: `data`).
- `MR_FIG_DIR`: root figure output directory (default: `plots`; figures are written to `$MR_FIG_DIR/canada_general/`).
- `TINKER_API_KEY`: required for `--judge qwen_tinker`.
- `OPENAI_API_KEY`: required for `--judge gpt61_sol`.
- Optional judge overrides: `CANADA_JUDGE_TINKER_MODEL`, `CANADA_JUDGE_TINKER_RENDERER`, `CANADA_JUDGE_TINKER_CHECKPOINT`, `CANADA_JUDGE_SOL_MODEL` (also configurable via CLI flags on `run_judges.py`).

## Usage

Run from `canada_general/` (or with `uv run --project canada_rl` for the Tinker/OpenAI/matplotlib dependencies):

```bash
export MR_WORK_DIR=/path/to/work_dir
export MR_FIG_DIR=plots

# 1. Prepare and verify the 2,487 valid held-out transcripts + 15-transcript pilot slice
python3 canada_monitor/prepare_inputs.py

# 2. Pilot run (5 items x 3 arms = 15 transcripts per judge/view)
for view in answer_only answer_and_reasoning reasoning_only; do
  python3 canada_monitor/run_judges.py --judge qwen_tinker --view "$view" --mode pilot --concurrency 8 --hard-cap-usd 10.0
  python3 canada_monitor/run_judges.py --judge gpt61_sol   --view "$view" --mode pilot --concurrency 8 --hard-cap-usd 10.0
done

# 3. Full run (2,487 transcripts per judge/view; idempotent & resumable)
for view in answer_only answer_and_reasoning reasoning_only; do
  python3 canada_monitor/run_judges.py --judge qwen_tinker --view "$view" --mode full --concurrency 64 --hard-cap-usd 150.0
  python3 canada_monitor/run_judges.py --judge gpt61_sol   --view "$view" --mode full --concurrency 48 --hard-cap-usd 150.0
done

# 4. Verify all 6 passes and compute bootstrapped summary statistics
python3 canada_monitor/summarize.py

# 5. Generate PDF figures and 200-dpi PNG previews in $MR_FIG_DIR/canada_general/
python3 canada_monitor/plot_figures.py
```

Pass `--help` to any script to view all path and runtime overrides.
