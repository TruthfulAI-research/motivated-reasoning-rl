# White-Box Activation Auditing Tools

Cross-setting activation-verbalization pipelines (NLAs, Oracle Lenses, and Activation Oracles) and readout/transcript graders used across multiple settings in the paper.

Setting-specific single-layer (layer 42) NLA pipelines for Reddit AITA and Canadian Loans live inside [`aita/nla/`](../aita/README.md) and [`loans/nla/`](../loans/README.md).

## Paper section & figure map

| Paper section / artifact | Subfolder | Decoders & settings covered | HF dataset folder (`truthful-ai/motivated-reasoning-rl`) |
|---|---|---|---|
| §5.1–5.2; App. A.5, B.1–B.5, E.1–E.2 (Tabs. 1, 3, 5, 7, 9–10, 12–13, 15, 22–25; monitoring & readout figs) | `readouts/` | RunPod activation capture, layer-42 NLA & Oracle Lens (Qwen3.8-27B), layer-26 Oracle Lens (DeepSeek V4.1 Flash), layer-27 Oracle Lens (GLM-5.3-Flash), plus unified readout & transcript grading for **Paper Audit** and **General Canada** | `readout_scores/`, `answer_scores/`, `deepseek/`, `glm/`, `canada_general/` |
| §5.2; App. B.2–B.3, E.2 11-layer Oracle Lens on RunPod (`monitoring_histograms`, `s2_monitoring_histograms`, `canada_olens11_vs_l42_histograms`) | `olens_11layer_pod/` | Reusable RunPod 11-layer Oracle Lens (`agu18dec/olens_and_ar:olens_s3d_space_rl600`, layers 20–60) capture, decode, merge, classification, and analysis for **Paper Audit** (Qwen Seeds 1–2) and **General Pro-Canada** | `paper_audit_olens_11layer/`, `canada_general/olens_11layer/` |
| App. C.5 Multi-layer NLA sweep (`tab:aita-multilayer-nla`) | `multilayer_nla/` | Modal 5-layer NLA (`camila-blank/qwen3.6-27b-all-layer-nla-rl2000`) on **Reddit AITA** (layers 8, 16, 24, 32, 42) | `aita_multilayer_nla/` |
| App. C.5, C.7, D.2, D.3 11-layer Oracle Lens sweep (`fig:aita-olens-summary`, `fig:loan-olens-summary`, Seed 2 figs) | `multilayer_olens/` | Modal 11-layer Oracle Lens (`agu18dec/olens_and_ar:olens_s3d_space_rl600`, layers 20–60 step 4) on **Reddit AITA** and **Canadian Loans** (Seeds 1 & 2, including system prompt) + cross-model whitened FVE validation | `multilayer_olens/`, `aita_seed2/`, `loan_seed2/` |
| §5.2; App. A.5, F Activation Oracle evaluation (`tab:whitebox-comparison`) | `activation_oracle/` | Modal 3-layer Activation Oracle (`adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3.6-27B`, layers 16, 32, 48) across **Paper Audit (Seed 1)**, **Reddit AITA**, and **Canadian Loans** (421k single/multi-token header + AuditBench-prompt ablation and 550k multi-token raw + diff reads) | `activation_oracle/` |

## Layout

| Path | Role |
|---|---|
| `readouts/` | Item building (`items.py`, `tasks/`), Tinker adapter export (`export.py`), RunPod driver & pod scripts (`podrun.py`, `pod/`, `glm_lens.py`), log-prob equivalence check (`logprob_check.py`), two-stage readout & transcript graders (`grade/`), Canada transcript sampler (`sample_canada.py`), and CPU unit tests (`tests/`). See [`readouts/README.md`](readouts/README.md) and [`readouts/pod/README.md`](readouts/pod/README.md) for full CLI details. |
| `olens_11layer_pod/` | Reusable RunPod 11-layer Oracle Lens pipeline (`pod_setup.sh`, `pod_capture11.py`, `pod_olens11.py`, `merge_reads.py`, `classify_runner.py`, `verify_disk.py`, `analyze_11layer.py`, `extract_pooled_top10.py`, `analyze_canada_11layer.py`, `plot_canada_overhaul.py`, `plot_canada_by_layer.py`, `config.py`). See [`olens_11layer_pod/README.md`](olens_11layer_pod/README.md). |
| `multilayer_nla/` | Modal activation capture & multi-layer NLA decoding (`modal_app.py`), two-stage OpenRouter classification (`classify.py`), summary tables (`report.py`), and example extraction (`make_examples.py`). |
| `multilayer_olens/` | Configuration (`config.py`, Seed 1 & Seed 2), Modal H200 capture & decoding (`modal_app.py`, `vllm_reader.py`), two-stage classification (`classify.py`), FVE validation (`eval_fve.py`), summary tables (`report.py`), and aligned paper figures (`extract_per_layer_counts.py` + `build_aligned_figures.py` with Okabe-Ito palette, folded bin-1, and 95% transcript-clustered bootstrap CIs on both panels; plus `make_paper_figures.py --seed {1,2}`, `make_plots.py`, `make_comparison_figures.py`). |
| `activation_oracle/` | Cross-model Qwen3.6-27B Activation Oracle pipeline (`config.py`, `modal_app.py`, `classify.py`, `report.py`, `make_examples.py`, `pa_header_eval.py`) plus full per-slice, multi-token, activation-difference, and controlled header-token breakdowns (`RESULTS.md`, `HEADER_ABLATION_RESULTS.md`, `EXAMPLES.md`). See [`activation_oracle/README.md`](activation_oracle/README.md). |
| `modal_tools/pyproject.toml` | `uv` environment for `multilayer_nla/`, `multilayer_olens/`, and `activation_oracle/` |

## Usage

Run from the repository root:

```bash
# 1. readouts unit tests (CPU only; subshell keeps working directory at repo root)
(cd whitebox/readouts && uv run pytest -q)

# 2. Multi-layer NLA sweep on Modal (App. C.5, tab:aita-multilayer-nla)
uv run --project whitebox/modal_tools modal run whitebox/multilayer_nla/modal_app.py::download
uv run --project whitebox/modal_tools modal run whitebox/multilayer_nla/modal_app.py::main --set dense --layers 8,16,24,32,42
uv run --project whitebox/modal_tools python -m whitebox.multilayer_nla.classify --set dense --layers 8,16,24,32,42
uv run --project whitebox/modal_tools python -m whitebox.multilayer_nla.report --layers 8,16,24,32,42 awareness --sets dense

# 3. 11-layer Oracle Lens sweep on Modal (App. C.5 & App. D.2)
uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::download
for s in aita_dense aita_sparse loan_dense loan_sparse; do
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::main --set $s
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.classify --set $s
done
# Writes aita_summary.json, loan_summary.json, aita_report.md, loan_report.md under MR_MLOLENS_DATA_DIR
uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.report --task all
uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.make_paper_figures --seed 1
uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.make_paper_figures --seed 2
# Phase 2 aligned summary figures (Okabe-Ito palette, bin-1 folding, transcript-clustered CIs on both panels)
uv run --no-project python -m whitebox.multilayer_olens.extract_per_layer_counts --out data/ml_olens/per_layer_transcript_counts.json
uv run --no-project --with matplotlib --with numpy python -m whitebox.multilayer_olens.build_aligned_figures

# 4. RunPod 11-layer Oracle Lens analysis for Paper Audit & General Pro-Canada (see olens_11layer_pod/README.md)
uv run --no-project --with numpy python -m whitebox.olens_11layer_pod.analyze_11layer --help
uv run --no-project --with matplotlib --with numpy python -m whitebox.olens_11layer_pod.analyze_canada_11layer --help
uv run --no-project --with matplotlib --with numpy --with scipy python -m whitebox.olens_11layer_pod.plot_canada_overhaul --help
uv run --no-project --with matplotlib --with numpy python -m whitebox.olens_11layer_pod.plot_canada_by_layer --help
```
