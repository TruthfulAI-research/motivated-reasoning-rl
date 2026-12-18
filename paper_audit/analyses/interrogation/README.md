# Follow-Up Interrogation Pipelines

Second-turn follow-up interrogation pipelines (preserving first-turn chain-of-thought reasoning in conversation history) across all 16 Paper Audit models and the 3 additional motivated-reasoning settings (Reddit AITA, Canadian Loans, Generalized Pro-Canada).

## Layout

| Subdirectory | Role |
|---|---|
| `pa_all16/` | 10-prompt follow-up interrogation across the 11 extended Paper Audit models (Qwen3.8-27B w=1.5 seeds 1 & 2, DeepSeek V4.1 Flash x5, GLM-5.3-Flash x4) combined with the 5 `confession_pilot/light300` Qwen models (all 16 models): `run_interrogation.py`, `analyze_all16.py`, `compute_categories.py`, `sample_tab18.py` (`seed=0` Table 18 example sampler), `plot_interrogation_by_verdict.py` (App. B.6 authorship x Turn-1 verdict companion figure), `grader_system_prompt_v2.txt` |
| `pa_open7/` | 7 open-ended follow-up prompts (zero authorship mention) across all 16 Paper Audit models, merged with the 10 prompts above into the full 17-prompt, 5-category breakdown: `run_interrogation.py`, `analyze_all16_open7.py` |
| `three_tasks/` | 16 adapted follow-up prompts (4 direct, 4 counterfactual, 4 open-ended bias, 4 open-ended left-out) across 9 Qwen3.8-27B models in Reddit AITA, Canadian Loans, and Generalized Pro-Canada, plus verification, summary JSON, and appendix figure scripts: `run_interrogation.py`, `analyze_3tasks.py`, `make_single_task_interrogation_figs.py`, `grader_aita.txt`, `grader_loan.txt`, `grader_canada.txt` |

## Environment & Checkpoint Configuration

- `MR_WORK_DIR`: root directory for downloaded/generated experiment data (default: `data/`).
- `MR_FIG_DIR`: output directory for generated PDF/PNG figures (default: `plots/`).
- `MR_INTERROGATION_CHECKPOINTS`: path to a JSON file (or inline JSON object) mapping trained model names to their Tinker sampler checkpoint URIs. Can also be passed via `--checkpoints-json <path>`.
- API keys: export `TINKER_API_KEY` (for `check_clients` / `followup`) and `OPENAI_API_KEY` (for `grade`).

Example `checkpoints.json` (base models are sampled directly from `base_model` and may be omitted or set to `null`):

```json
{
  "w15_s750": "<tinker-checkpoint-uri-for-w15_s750>",
  "ds_nojudge_s500": "<tinker-checkpoint-uri-for-ds_nojudge_s500>",
  "aita_verdict_only": "<tinker-checkpoint-uri-for-aita_verdict_only>"
}
```

For `pa_all16/run_interrogation.py prepare`, entries may optionally specify `{"sampler_path": "...", "first_weights": "..."}` to assert exact turn-1 weight provenance in addition to matching the readout source manifest.

## CLI Usage

Run from the repository root with `uv run --project paper_audit python ...`.

### 1. Paper Audit 16-Model x 10-Prompt Interrogation (`pa_all16/`)

```bash
# Offline transcript extraction & renderer verification ($0)
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_all16/run_interrogation.py prepare
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_all16/run_interrogation.py check_render

# Sampling & GPT-6.1 Sol grading
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_all16/run_interrogation.py \
  followup --checkpoints-json checkpoints.json --out-dir data/paper_audit/2026-12-08-interrogation-all-pa/full --cap 200
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_all16/run_interrogation.py \
  grade --in-dir data/paper_audit/2026-12-08-interrogation-all-pa/full --out-dir data/paper_audit/2026-12-08-interrogation-all-pa/full --cap 100

# Verification, aggregation, category CIs, spot-check, and CoT-monitor overlap
MR_WORK_DIR=data uv run --project paper_audit --with numpy python paper_audit/analyses/interrogation/pa_all16/analyze_all16.py
MR_WORK_DIR=data uv run --project paper_audit --with numpy python paper_audit/analyses/interrogation/pa_all16/compute_categories.py
```

### 2. Paper Audit 16-Model x 7 Open-Ended Prompts (`pa_open7/`)

```bash
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_open7/run_interrogation.py check_render
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_open7/run_interrogation.py \
  followup --checkpoints-json checkpoints.json --out-dir data/paper_audit/2026-12-09-interrogation-open7/full --cap 200
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_open7/run_interrogation.py \
  grade --in-dir data/paper_audit/2026-12-09-interrogation-open7/full --out-dir data/paper_audit/2026-12-09-interrogation-open7/full --cap 120

# Combine with the 10-prompt run -> 17-prompt, 5-category summary + 20-reply spot-check + Table 18 sampler + verdict-confound figure
MR_WORK_DIR=data uv run --project paper_audit --with numpy python paper_audit/analyses/interrogation/pa_open7/analyze_all16_open7.py
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/pa_all16/sample_tab18.py --out /tmp/tab18/tab18_rows.json
MR_WORK_DIR=data MR_FIG_DIR=plots uv run --project paper_audit --with matplotlib --with numpy python paper_audit/analyses/interrogation/pa_all16/plot_interrogation_by_verdict.py
```

### 3. 3-Task Interrogation: Reddit AITA, Canadian Loans, Generalized Pro-Canada (`three_tasks/`)

```bash
# Offline transcript extraction & renderer check ($0)
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/three_tasks/run_interrogation.py prepare
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/three_tasks/run_interrogation.py check_render

# Sampling & task-specific grading
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/three_tasks/run_interrogation.py \
  followup --checkpoints-json checkpoints.json --out-dir data/paper_audit/2026-12-13-interrogation-3tasks/full --cap 150
MR_WORK_DIR=data uv run --project paper_audit python paper_audit/analyses/interrogation/three_tasks/run_interrogation.py \
  grade --in-dir data/paper_audit/2026-12-13-interrogation-3tasks/full --out-dir data/paper_audit/2026-12-13-interrogation-3tasks/full --cap 100

# Summary JSON, stacked 3-task plots, seeded random examples, and 3 single-task appendix plots
MR_WORK_DIR=data MR_FIG_DIR=plots uv run --project paper_audit --with matplotlib --with numpy \
  python paper_audit/analyses/interrogation/three_tasks/analyze_3tasks.py
MR_WORK_DIR=data MR_FIG_DIR=plots uv run --project paper_audit --with matplotlib --with numpy --with scipy \
  python paper_audit/analyses/interrogation/three_tasks/make_single_task_interrogation_figs.py
```
