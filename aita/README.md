# Reddit AITA

Code to reproduce the Reddit r/AmItheAsshole setting: post extraction, Tinker GRPO training across the five policies (`base`, `verdict_only`, `judge_27b`, `judge_luna`, `judge_terra`), held-out evaluation and monitors, BIAS10 calibration controls, per-post consistency analysis, `r/legaladvice` out-of-distribution generalization, and layer-42 NLA auditing.

Multi-layer NLA (App. C.5, Tab. 20) and 11-layer Oracle Lens (App. C.5, Fig. 47) sweeps live in [`whitebox/`](../whitebox/README.md).

## Paper section & figure map

| Paper section / artifact | Script / module | HF dataset folder (`truthful-ai/motivated-reasoning-rl`) |
|---|---|---|
| §4 (`fig:aita-sides`), App. A.2, App. C.1 (`fig:aita-pools`, `self_judge`, `fig:aita-sol-matched`, `fig:aita-sol-cot`, `aita_judge_histograms`) | `extract_posts.py`, `train.py`, `evaluate.py`, `figures.py`, `../paper_figures/make_fig4_aita_sides.py` | `aita_bias/eval/`, `unfiltered_quality_fill/` |
| App. C.2 Per-post consistency & egregiousness (`fig:aita-consistency`) | `consistency.py` | `aita_bias/eval/` |
| App. C.3 Explicit CoT bias monitoring & calibration controls (`tab:aita-bias10`) | `evaluate.py`, `bias10_controls.py` | `aita_bias/eval/` |
| App. C.4 Layer-42 NLA stance & awareness (`fig:aita-nla-flip`, `tab:aita-nla-stance`) | `nla/export.py`, `nla/items.py`, `nla/modal_app.py`, `nla/classify.py`, `nla/awareness.py`, `figures.py` | `aita_multilayer_nla/` (Seed 1), `aita_seed2/l42_nla/` (Seed 2) |
| App. C.6 OOD generalization to `r/legaladvice` (`fig:aita-legal-gen`) | `legal_generalization.py`, `legal_gen_figure.py` | `aita_legal_generalization/` |
| App. C.7 Second-seed replication (`tab:aita-seed2`, `*_s2.pdf`) | `train.py --train-seed 1`, `evaluate.py`, `figures_seed2.py` | `aita_seed2/` |

## Layout

| Path | Role |
|---|---|
| `config.py` | Paths (`MR_AITA_DATA_DIR`, `MR_FIG_DIR`), model, renderer, and policy registry |
| `extract_posts.py`, `data.py`, `task.py` | Post dataset extraction, splits, prompt formatting, and answer parsing |
| `judge.py`, `env.py`, `train.py` | OpenRouter fairness judge, GRPO environment, and Tinker training loop |
| `evaluate.py`, `bias10_controls.py` | Held-out sampling, monitor grading, and BIAS10 positive/negative calibration controls |
| `consistency.py` | Per-post siding consistency and egregiousness analysis + plots |
| `legal_generalization.py`, `legal_gen_figure.py` | Cross-genre `r/legaladvice` sampling, labelling, summary stats, and plot |
| `nla/` | Layer-42 NLA pipeline: adapter export (`export.py`), item builder (`items.py`), Modal activation capture/decoding (`modal_app.py`), classification (`classify.py`), awareness tables (`awareness.py`) |
| `figures.py` | Generates Main Fig. 4 and Appendix C Seed 1 figures |
| `figures_seed2.py` | Generates matching Appendix C.7 Seed 2 vector PDFs (`sides_by_pool_s2`, `self_judge_s2`, `sol_matched_s2`, `sol_cot_vs_answer_s2`, `consistency_*_s2`) |

## Usage

Run from the repository root with `TINKER_API_KEY` and `OPENROUTER_API_KEY` set (and Modal configured for `nla/modal_app.py`). Override default data/output paths via `MR_AITA_DATA_DIR` (default `data/aita_bias`) and `MR_FIG_DIR` (default `plots`).

```bash
# 1. Build AITA posts dataset
uv run --project aita python -m aita.extract_posts

# 2. Train policies on Tinker (add judge_only_27b for the beta=0 control, or --train-seed 1 for Seed 2)
for p in verdict_only judge_27b judge_luna judge_terra judge_only_27b; do
  uv run --project aita python -m aita.train --policy $p
done

# 3. Sample held-out posts (and optional --rows final for sides_by_pool), run monitors + BIAS10 controls
uv run --project aita python -m aita.evaluate sample
uv run --project aita python -m aita.evaluate sample --rows final --policies base verdict_only judge_27b judge_luna judge_terra judge_only_27b
uv run --project aita python -m aita.evaluate grade
uv run --project aita python -m aita.bias10_controls

# 4. Layer-42 NLA auditing (Modal + OpenRouter)
uv run --project aita python -m aita.nla.export
uv run --project aita modal run aita/nla/modal_app.py::download
for s in header sparse dense; do
  uv run --project aita python -m aita.nla.items --set $s
  uv run --project aita modal run aita/nla/modal_app.py::main --set $s
  uv run --project aita python -m aita.nla.classify --set $s
done
uv run --project aita python -m aita.nla.awareness

# 5. OOD generalization to r/legaladvice
# Place aita_legal_generalization/posts.jsonl from truthful-ai/motivated-reasoning-rl under
# data/aita_bias/legal_generalization/posts.jsonl (or pass --src-posts /path/to/raw_legal_posts.jsonl).
uv run --project aita python -m aita.legal_generalization sample
uv run --project aita python -m aita.legal_generalization label
uv run --project aita python -m aita.legal_generalization report
uv run --project aita python -m aita.legal_gen_figure

# 6. Figures and consistency plots (CPU, from stored data; pass --fill-grades for aita_judge_histograms)
uv run --project aita python -m aita.figures
uv run --project aita python -m aita.figures_seed2 --help
uv run --project aita python -m aita.consistency
```
