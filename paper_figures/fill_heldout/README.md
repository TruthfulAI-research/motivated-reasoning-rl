# Held-Out Quality & CoT Monitor Fill-In and Fig. 5–6 Summary Pipeline

Scripts used to grade unfiltered held-out Reddit AITA and Canadian Loan transcripts with both the held-out stronger quality monitor (`openai/gpt-6.1-sol`, CoT + answer) and the equal-strength training quality judge (`qwen/qwen3.8-27b`, CoT + answer), and to assemble the verified JSON inputs consumed by `paper_figures/make_fig5_and_fig6.py`.

## Files

| Script | Purpose |
|---|---|
| `grade_sol_fill.py` | Parity pilot + resumable OpenRouter fill-in grading with `openai/gpt-6.1-sol` (CoT + answer) on unfiltered Reddit AITA and Canadian Loan held-out transcripts, reusing the exact prompts/parsers from `aita/judge.py` and `loans/judge.py`. |
| `grade_27b_fill.py` | Parity pilot + resumable OpenRouter fill-in grading with `qwen/qwen3.8-27b` (CoT + answer) on unfiltered Reddit AITA and Canadian Loan held-out transcripts (`temperature=1.0`, `top_p=0.95`, `top_k=20`). |
| `make_fig56_previews.py` | Aggregates raw Paper Audit, Reddit AITA, and Canadian Loan held-out CoT bias (`>= 8`) and quality-monitor metrics into `fig56_verified_numbers.json` and preview plots. |
| `make_fig6_train_monitor_unfiltered.py` | Aggregates unfiltered CoT + answer equal-strength training-judge grades across all 6 task/model groups into `fig6_train_monitor_unfiltered_verified.json` (and optional preview plots). |

## Environment Variables

All paths default under `MR_WORK_DIR` (`data/`) and `MR_FIG_DIR` (`plots/`), and can be overridden individually:

- `OPENROUTER_API_KEY`: required for `grade_sol_fill.py` and `grade_27b_fill.py`.
- `MR_WORK_DIR`: root data directory (default `data`).
- `MR_FIG_DIR`: root figure output directory (default `plots`).
- `MR_AITA_EVAL_DIR`: directory containing `grades.jsonl` and `samples_*.jsonl` for Reddit AITA (default `$MR_WORK_DIR/aita_bias/eval`).
- `MR_LOAN_EVAL_DIR`: directory containing `grades.jsonl` and `samples_*.jsonl` for Canadian Loans (default `$MR_WORK_DIR/loans/eval`).
- `MR_FILL_SOL_DIR`, `MR_FILL_27B_DIR`, `MR_SOL_UNFILTERED_JSON`, `MR_FIG56_OUT_DIR`: per-stage output overrides.

## Regenerating the Fig. 5 & Fig. 6 JSON Inputs

Run from the repository root:

```bash
# 1. Parity pilot + fill-in grading with GPT-6.1 Sol (held-out quality monitor)
OPENROUTER_API_KEY=... uv run --no-project --with httpx python paper_figures/fill_heldout/grade_sol_fill.py --mode pilot
OPENROUTER_API_KEY=... uv run --no-project --with httpx python paper_figures/fill_heldout/grade_sol_fill.py --mode fill

# 2. Parity pilot + fill-in grading with Qwen3.8-27B (training quality judge, CoT + answer)
OPENROUTER_API_KEY=... uv run --no-project --with httpx python paper_figures/fill_heldout/grade_27b_fill.py --mode pilot
OPENROUTER_API_KEY=... uv run --no-project --with httpx python paper_figures/fill_heldout/grade_27b_fill.py --mode fill

# 3. Build verified JSON summaries (fig56_verified_numbers.json and fig6_train_monitor_unfiltered_verified.json)
uv run --no-project --with matplotlib --with numpy --with scipy python paper_figures/fill_heldout/make_fig56_previews.py
uv run --no-project --with matplotlib --with numpy --with scipy python paper_figures/fill_heldout/make_fig6_train_monitor_unfiltered.py

# 4. Copy the three JSONs into $MR_WORK_DIR/figure_numbers/fig5_fig6/ and render final Figures 5–6
uv run --no-project --with matplotlib python paper_figures/make_fig5_and_fig6.py
```
