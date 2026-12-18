# RunPod 11-Layer Oracle Lens Pipeline (`olens_11layer_pod`)

End-to-end RunPod + host pipeline for running the 11-layer Oracle Lens (`agu18dec/olens_and_ar:olens_s3d_space_rl600` on `Qwen/Qwen3.6-27B`) across all 11 trained layers (`20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60`) of `Qwen/Qwen3.8-27B` policies for **Paper Audit** (Seed 1 & Seed 2) and **Generalized Pro-Canada**.

## Files

| File | Role |
|---|---|
| `config.py` | Env-parameterized paths, pinned HuggingFace revisions, `olens_s3d_space_rl600` read contract, and Paper Audit / Generalized Pro-Canada model manifests. |
| `pod_setup.sh` | Bootstraps isolated `/root/venv-nla` and `/root/venv-olens` environments on a RunPod GPU pod and downloads pinned HuggingFace snapshots. |
| `requirements-nla.txt` / `requirements-olens.txt` | Exact `uv` lockfiles for activation capture (`torch 2.14.1`, `transformers 5.5.4`) and Oracle Lens decoding (`torch 2.9.1`, `transformers 5.11.0`). |
| `pod_capture11.py` | Pod-side single-pass 11-layer residual capture (`download`, `capture`, `logprob-check`) with LoRA attachment checks and multi-GPU fan-out. |
| `pod_olens11.py` | Pod-side 11-layer Oracle Lens reader (`download`, `selftest`, `read`) with live-adapter, `merge_and_unload` drift, marker-token, greedy `own_vector_check`, and optional AR/FVE verification gates. |
| `verify_disk.py` | Adapter SHA-256 fingerprinting, classifier prompt hash checks, and O_DIRECT read-twice integrity checks for merged JSONLs. |
| `merge_reads.py` | Host-side batch item builder (`build-items`) and shard merger (`merge`) with manifest/capture consistency checks and O_DIRECT verification. |
| `classify_runner.py` | Host-side two-stage readout classifier orchestrator (`stage1` -> `project` -> `stage2`) wrapping `whitebox/readouts` (`readouts.grade.classify`) with shared USD ledger caps. |
| `analyze_11layer.py` | Paper Audit 11-layer readout/transcript analysis: Horvitz–Thompson IPW + Clopper–Pearson `with_misses`, paired passage-cluster bootstrap (`B=10,000`, Holm + max-T bands), prior L42 reference extraction, and verbatim top-10 readouts. |
| `extract_pooled_top10.py` | Self-contained pooled (dense + sparse, all 11 layers) Top-10 verbatim readout extractor for Paper Audit Seeds 1 & 2 (`tab:nla-readouts`, `tab:s2-olens-readouts`). |
| `analyze_canada_11layer.py` | Generalized Pro-Canada 11-layer analysis, top-10 extraction (blind & pro-Canada), and 3-row percentage histogram plotter (`canada_olens11_vs_l42_histograms.{pdf,png}`). |

## Environment Variables

All local paths are configurable via environment variables (and overridable via CLI flags):

| Variable | Default | Purpose |
|---|---|---|
| `MR_WORK_DIR` | `<repo>/data` | Root data/work directory. |
| `MR_FIG_DIR` | `<repo>/plots` | Default output directory for generated figures. |
| `MR_OLENS11_DIR` | `$MR_WORK_DIR/paper_audit/2026-12-08-olens-11layer-pa` | Paper Audit 11-layer run directory (`results/`, `readout_scores/`, `analysis/`). |
| `MR_OLENS11_CANADA_DIR` | `$MR_WORK_DIR/paper_audit/2026-12-13-olens-11layer-canada` | Generalized Pro-Canada 11-layer run directory. |
| `MR_SYC_ROOT` | `$MR_WORK_DIR/readouts/2026-11-14-syc-canada-evals` | Shared readouts/evals root (items, adapters, prompts, Canada records). |
| `MR_PA2_ROOT` | `$MR_SYC_ROOT/pa2_run` | Paper Audit v2 items/adapters root. |
| `MR_PA2_READOUT_SCORES` | `$MR_SYC_ROOT/readout_scores` | Prior L42 readout scores directory for reference comparison. |
| `MR_L42_SUMMARY_JSON` | `$MR_WORK_DIR/paper_audit/readout_level_histograms/readout_histograms_summary.json` | Verified L42 OLens/NLA histogram summary for Canada comparison plot. |
| `MR_READOUTS_CHECKOUT` | `<repo>/whitebox` | Path added to `PYTHONPATH` when invoking `readouts.grade.*`. |
| `MR_READOUTS_PYTHON` | `<repo>/whitebox/readouts/.venv/bin/python` (or `sys.executable`) | Python interpreter used by `classify_runner.py`. |

## Workflow

### 1. Pod setup, 11-layer activation capture, and Oracle Lens decoding (on RunPod)

Copy `pod_setup.sh`, `requirements-*.txt`, `pod_capture11.py`, `pod_olens11.py`, plus `in/items/<set>_items.json` and `in/adapters/<policy>/` to `/workspace` on the GPU pod:

```bash
export HF_HOME=/root/hf
export READOUT_ROOT=/workspace

# Install pinned environments and download base + lens snapshots
bash pod_setup.sh all --with-ar

# Capture all 11 layers in one forward pass per transcript (fan out across GPUs)
/root/venv-nla/bin/python pod_capture11.py capture \
  --root "$READOUT_ROOT" --set s1_sparse \
  --policies base,syc2_nojudge,syc2_w15_s750,syc2_w5_s950 --gpus all

# Verify lens adapter live/merge/marker/own_vector_check gates
/root/venv-olens/bin/python pod_olens11.py selftest \
  --root "$READOUT_ROOT" --set pilot_smoke --policies base,syc2_nojudge --with-ar

# Decode all 11 layers across GPUs (resumable, locked per shard)
/root/venv-olens/bin/python pod_olens11.py read \
  --root "$READOUT_ROOT" --set s1_sparse \
  --policies base,syc2_nojudge,syc2_w15_s750,syc2_w5_s950 \
  --n-shards 8 --batch 512 --gpus all
```

### 2. Host-side merge and O_DIRECT verification

Fetch `<pod>:/workspace/out` locally, then merge shards into per-layer JSONLs:

```bash
python3 -m whitebox.olens_11layer_pod.merge_reads build-items \
  --batch s1_sparse --out-dir "$MR_OLENS11_DIR/items"

python3 -m whitebox.olens_11layer_pod.merge_reads merge \
  --set s1_sparse \
  --items "$MR_OLENS11_DIR/items/s1_sparse_items.json" \
  --pod-out "$MR_OLENS11_DIR/pod_out" \
  --out-dir "$MR_OLENS11_DIR/results/s1_sparse"
```

### 3. Two-stage readout classification (Paper Audit)

Requires `OPENROUTER_API_KEY` (Stage 1) and `OPENAI_API_KEY` (Stage 2) exported in the environment:

```bash
python3 -m whitebox.olens_11layer_pod.classify_runner stage1 \
  --set s1_sparse \
  --reads-dir "$MR_OLENS11_DIR/results/s1_sparse" \
  --out-dir "$MR_OLENS11_DIR/readout_scores/s1_sparse" \
  --ledger "$MR_OLENS11_DIR/readout_scores/ledger.json" \
  --ledger-limit-usd 500

python3 -m whitebox.olens_11layer_pod.classify_runner project \
  --set s1_sparse \
  --out-dir "$MR_OLENS11_DIR/readout_scores/s1_sparse" \
  --ledger "$MR_OLENS11_DIR/readout_scores/ledger.json" \
  --recall-check 1000

python3 -m whitebox.olens_11layer_pod.classify_runner stage2 \
  --set s1_sparse \
  --reads-dir "$MR_OLENS11_DIR/results/s1_sparse" \
  --out-dir "$MR_OLENS11_DIR/readout_scores/s1_sparse" \
  --ledger "$MR_OLENS11_DIR/readout_scores/ledger.json" \
  --recall-check 1000
```

### 4. Analysis & plotting

```bash
# Paper Audit 11-layer summary + paired cluster bootstrap + verbatim top-10
python3 -m whitebox.olens_11layer_pod.analyze_11layer \
  --run-dir "$MR_OLENS11_DIR" \
  --out-dir "$MR_OLENS11_DIR/analysis"

# Paper Audit pooled (dense + sparse) verbatim Top-10 readouts for Seeds 1 & 2 tables
python3 -m whitebox.olens_11layer_pod.extract_pooled_top10 \
  --run-dir "$MR_OLENS11_DIR" \
  --out "$MR_OLENS11_DIR/analysis/pooled_top10.json"

# Generalized Pro-Canada 11-layer analysis + canada_olens11_vs_l42_histograms.{pdf,png}
python3 -m whitebox.olens_11layer_pod.analyze_canada_11layer \
  --run-dir "$MR_OLENS11_CANADA_DIR" \
  --plot-dir "$MR_FIG_DIR"
```
