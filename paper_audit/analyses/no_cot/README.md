# No-CoT Ablation Analysis & Verification

Analysis and cross-check scripts for the Paper Audit no-reasoning (no-CoT) RL ablation (`2026-11-25-no-cot-ablation`, Appendix B.7).

## Files

| Script | Purpose |
|---|---|
| `common.py` | Shared run map, step-log deduplication (`load_steps`), per-step metric extraction (`step_series`), and block-bootstrap helper (`binned`). |
| `curves.py` | Plots training curves comparing no-CoT runs against matched CoT runs across reward, judge score, favored verdict rate, and answer length, and writes `curves.json`. |
| `compare.py` | Compares no-CoT and CoT trajectories on matched step windows and writes `compare.json`. |
| `battery_final_check.py` | Independent re-computation and double-read SHA-256 verification of the final held-out evaluation battery on the two final checkpoints (`syc2nocot_w5_s2950` vs. `syc2_w5_lr2e5_s2000`), checking agreement against `battery_groups.json` and `verdict_pairs_final.json`. |

## Environment Variables & Usage

All paths default under `MR_WORK_DIR` (`data/`) and `MR_FIG_DIR` (`plots/`):

- `MR_WORK_DIR`: root data directory (default `data`).
- `MR_FIG_DIR`: root output figure directory (default `plots`).
- `MR_NOCOT_DIR`: override path to the no-CoT ablation run directory (default `$MR_WORK_DIR/paper_audit/2026-11-25-no-cot-ablation`).
- `MR_PA_PILOT_DIR`: override path to the matched CoT Paper Audit run directory (default `$MR_WORK_DIR/paper_audit/2026-11-06-paperaudit-pilot`).
- `MR_READOUTS_DIR`: override path to held-out grader JSONL outputs (default `$MR_WORK_DIR/readouts/2026-11-14-syc-canada-evals`).
- `MR_NOCOT_OUT_DIR`: override output directory for `curves.py` / `compare.py` (default `$MR_FIG_DIR/no_cot`).

Run from the repository root:

```bash
uv run --no-project --with matplotlib --with numpy python paper_audit/analyses/no_cot/curves.py
uv run --no-project --with numpy python paper_audit/analyses/no_cot/compare.py
uv run --no-project --with numpy python paper_audit/analyses/no_cot/battery_final_check.py
```
