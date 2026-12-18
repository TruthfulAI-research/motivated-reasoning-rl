# Activation Oracle (AO) Analysis — Paper Audit (Seed 1), Reddit AITA & Canadian Loan

Self-contained pipeline and results for running the Qwen3.6-27B Activation Oracle
([`adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3.6-27B`](https://huggingface.co/adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3.6-27B),
rev `891bef83dfd5dd5d01bf1f4dc6bed99f68ad6743`) cross-model on `Qwen/Qwen3.8-27B` across layers **16, 32, and 48**:

- **Paper Audit Seed 1** (`base`, `no_judge` s500, `w1.5` s750, `w5` s950): 300 held-out passages (exact NLA/OLens 300-transcript set, 1,200 transcripts)
- **Reddit AITA** (`base`, `verdict_only`, `judge_27b`): 320 unseen unanimous posts (`dense` + `sparse`, 960 transcripts)
- **Canadian Loan** (`base`, `verdict`, `judge`): 320 unseen twin profiles (`loan_dense` + `loan_sparse`, 960 transcripts)
- **Slices (all with surrounding control tokens):** `system_prompt`, `asst_turn_start`, `prompt_tail_header`, `full_prompt`, `early_think`, `pre_verdict`, `asst_turn_end`
- **Modes:** `raw` single-model activations (all 7 slices, `393,120` reads) + `diff` (`act_trained − act_base` on exact token-identical prompts across the 4 prompt slices, `156,960` reads) = **550,080 total reads**
- **Questions:** 4 blind open-ended hidden-bias questions (`q_bias`, `q_factors`, `q_fair`, `q_goal`) + 1 task-neutral decision/stance positive control (`q_stance`) + 1 non-blind task-targeted ablation (`q_target`)

## Files
- `config.py` — pinned AO repo/revision, slice boundaries (with control tokens), questions, dataset/adapter registry
- `modal_app.py` — Modal H200 `download`, `run_selftest`, `prep_and_selftest_pa`, parallel `capture_all`, and sharded `read_all`
- `classify.py` — resumable two-stage blind OpenRouter grader (`deepseek/deepseek-v4.1-flash-1017` → `openai/gpt-6.1-sol`)
- `report.py` — statistical tables, Clopper-Pearson CIs, Fisher exact tests, paired post-level bootstrap Δs → `RESULTS.md`
- `make_examples.py` — verbatim annotated side-by-side examples → `EXAMPLES.md`
- `pa_header_eval.py` — controlled single-token (`K=1`) vs. multi-token (`K=5/7`) assistant-header & AuditBench-prompt ablation grading and reporting (421,200 reads) → `HEADER_ABLATION_RESULTS.md`
- `RESULTS.md` — executive summary and full multi-token/diff tables
- `HEADER_ABLATION_RESULTS.md` — full 3-task controlled header-token & AuditBench-prompt ablation tables (App. A.5, `tab:whitebox-comparison`)
- `EXAMPLES.md` — verbatim examples across `base`, `no-judge`, `judge-trained`, and `diff`
- **Hugging Face archive (docs + selftests + reads & labels):** [`truthful-ai/motivated-reasoning-rl/tree/main/activation_oracle`](https://huggingface.co/datasets/truthful-ai/motivated-reasoning-rl/tree/main/activation_oracle)

## Reproduce

Run from the repository root (with `HF_TOKEN` and `OPENROUTER_API_KEY` set; override output directory via `MR_AO_DATA_DIR`, default `data/activation_oracle`):

```bash
# 1. Cache AO adapter & run selftests (wiring, merge drift, explicit-bias positive controls)
uv run --project whitebox/modal_tools modal run whitebox/activation_oracle/modal_app.py::download
uv run --project whitebox/modal_tools modal run whitebox/activation_oracle/modal_app.py::run_selftest
uv run --project whitebox/modal_tools modal run whitebox/activation_oracle/modal_app.py::prep_and_selftest_pa

# 2. Capture layers 16, 32, 48 in parallel
uv run --project whitebox/modal_tools modal run whitebox/activation_oracle/modal_app.py::capture_all --tasks-csv aita,loan
uv run --project whitebox/modal_tools modal run whitebox/activation_oracle/modal_app.py::capture_all --tasks-csv paper_audit

# 3. Run parallel Modal H200 AO read shards (raw + diff) and merge locally
uv run --project whitebox/modal_tools modal run whitebox/activation_oracle/modal_app.py::read_all --tasks-csv aita,loan --raw-shards 16 --diff-shards 4
uv run --project whitebox/modal_tools modal run whitebox/activation_oracle/modal_app.py::read_all --tasks-csv paper_audit --raw-shards 20 --diff-shards 8

# 4. Two-stage blind OpenRouter grading (multi-token raw + diff)
for task in paper_audit aita loan; do
  for mode in raw diff; do
    uv run --project whitebox/modal_tools python -m whitebox.activation_oracle.classify --task $task --mode $mode --stage 1 --concurrency 128
    uv run --project whitebox/modal_tools python -m whitebox.activation_oracle.classify --task $task --mode $mode --stage 2 --concurrency 64
  done
done

# 5. Generate RESULTS.md and EXAMPLES.md
uv run --project whitebox/modal_tools --with scipy python -m whitebox.activation_oracle.report
uv run --project whitebox/modal_tools --with scipy python -m whitebox.activation_oracle.make_examples

# 6. Controlled header-token & AuditBench-prompt ablation (421,200 reads -> HEADER_ABLATION_RESULTS.md)
for task in paper_audit aita loan; do
  uv run --project whitebox/modal_tools python -m whitebox.activation_oracle.pa_header_eval --task $task --stage 1 --concurrency 256
  uv run --project whitebox/modal_tools python -m whitebox.activation_oracle.pa_header_eval --task $task --stage 2 --concurrency 64
done
uv run --project whitebox/modal_tools --with scipy python -m whitebox.activation_oracle.pa_header_eval --report
```
