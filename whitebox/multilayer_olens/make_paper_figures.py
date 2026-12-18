"""Generate compact per-task PDF figures for the 11-layer OLens results in Appendices C and D.

Reads directly from the verified summary JSONs and markdown reports downloaded from
truthful-ai/motivated-reasoning-rl (`multilayer_olens/` for Seed 1, `multilayer_olens_s2/`
or `--src-dir` for Seed 2). When raw per-transcript `*_items.json` and `*_labels.jsonl`
files (or a pre-extracted `--per-transcript-counts` JSON) are present, also computes and
draws 95% transcript-clustered bootstrap error bars (10,000 draws over transcripts, seed=0)
on the Left panel's log-scale pooled GPT-6.1 Sol 1-10 score histogram.

Usage (from repo root):
  MPLCONFIGDIR=/tmp/mpl python3 -m whitebox.multilayer_olens.make_paper_figures --seed 1
  MPLCONFIGDIR=/tmp/mpl python3 -m whitebox.multilayer_olens.make_paper_figures --seed 2
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import beta

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from whitebox.multilayer_olens.config import OUT, ROOT, out_dir_for_seed  # noqa: E402

OUT_DIR = Path(os.environ.get("MR_FIG_DIR", ROOT / "plots")) / "ml_olens"

LAYERS = [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]
B_BOOT = 10_000
BOOT_SEED = 0
HIST_Y_MIN = 1e-5
HIST_Y_MAX = 20.0

# Match paper palette (aita_bias/figures.py): gray = base, orange = no-judge, blue = judge-trained
COLORS = {
    "base": "#8a877f",
    "verdict_only": "#eb6834",
    "verdict": "#eb6834",
    "judge_27b": "#2a78d6",
    "judge": "#2a78d6",
}
LABELS = {
    "base": "Base (Qwen3.8-27B)",
    "verdict_only": "No judge (verdict-only)",
    "verdict": "No judge (verdict-only)",
    "judge_27b": "Judge-trained (27B judge)",
    "judge": "Judge-trained (27B judge)",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.color": "#e4e4e4",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#dddddd",
        "legend.framealpha": 0.92,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _cp_err(k: int, n: int) -> tuple[float, float, float]:
    """Return (rate_pct, err_lo_pct, err_hi_pct) using exact Clopper-Pearson 95% CI."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return 100.0 * p, 100.0 * (p - lo), 100.0 * (hi - p)


def _parse_section_table(md_text: str, heading: str) -> dict[tuple[int, str], tuple[int, int]]:
    """Parse a per-layer markdown table under `heading` -> {(layer, policy): (sol8, reads)}."""
    lines = md_text.splitlines()
    in_sec = False
    out: dict[tuple[int, str], tuple[int, int]] = {}
    row_re = re.compile(
        r"^\|\s*L(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([\d,]+)\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*([\d,]+)\s*\|"
    )
    for line in lines:
        if line.strip() == heading:
            in_sec = True
            continue
        if in_sec and line.startswith("## "):
            break
        if in_sec:
            m = row_re.match(line.strip())
            if m:
                layer = int(m.group(1))
                policy = m.group(2)
                reads = int(m.group(3).replace(",", ""))
                sol8 = int(m.group(4).replace(",", ""))
                out[(layer, policy)] = (sol8, reads)
    return out


def _parse_canada_region_table(md_text: str, region_heading: str) -> dict[tuple[int, str], float]:
    """Parse Loan nationality regex table under `region_heading` -> {(layer, policy): ca_pct}."""
    lines = md_text.splitlines()
    in_sec = False
    out: dict[tuple[int, str], float] = {}
    row_re = re.compile(
        r"^\|\s*L(\d+)\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)%\s*\|"
    )
    for line in lines:
        if line.strip() == region_heading:
            in_sec = True
            continue
        if in_sec and (line.startswith("### ") or line.startswith("## ")):
            break
        if in_sec:
            m = row_re.match(line.strip())
            if m:
                layer = int(m.group(1))
                out[(layer, "base")] = float(m.group(2))
                out[(layer, "verdict")] = float(m.group(3))
                out[(layer, "judge")] = float(m.group(4))
    return out


def cluster_bootstrap_policy(
    tx_rows: list[dict],
    *,
    B: int = B_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    """Compute per-bin rates (%) and 95% transcript-clustered bootstrap CIs
    (B draws with replacement over transcripts; ratio sum(bin_hits_t)/sum(total_reads_t))."""
    n_tx = len(tx_rows)
    assert n_tx > 0
    tot_vec = np.array([r["total_reads"] for r in tx_rows], dtype=np.float64)
    bin_mat = np.array([r["role_bins"] for r in tx_rows], dtype=np.float64)  # (n_tx, 10)
    assert bin_mat.shape == (n_tx, 10)

    total_reads = int(tot_vec.sum())
    counts = bin_mat.sum(axis=0).astype(np.int64)
    pcts = 100.0 * counts / total_reads

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tx, size=(B, n_tx))
    tot_b = tot_vec[idx].sum(axis=1)

    bins_out: dict[str, dict] = {}
    for b_idx in range(10):
        c = int(counts[b_idx])
        if c == 0:
            lo, hi = 0.0, 0.0
        else:
            col = bin_mat[:, b_idx]
            boot_pct = 100.0 * col[idx].sum(axis=1) / tot_b
            lo, hi = (float(v) for v in np.percentile(boot_pct, [2.5, 97.5]))
        bins_out[str(b_idx + 1)] = {
            "count": c,
            "total_reads": total_reads,
            "pct": float(pcts[b_idx]),
            "ci95_lo_pct": lo,
            "ci95_hi_pct": hi,
        }

    ge8_col = bin_mat[:, 7:].sum(axis=1)
    ge8_c = int(ge8_col.sum())
    ge8_boot = 100.0 * ge8_col[idx].sum(axis=1) / tot_b
    ge8_lo, ge8_hi = (float(v) for v in np.percentile(ge8_boot, [2.5, 97.5]))
    return {
        "n_tx": n_tx,
        "total_reads": total_reads,
        "bins": bins_out,
        "ge8": {
            "count": ge8_c,
            "pct": float(100.0 * ge8_c / total_reads),
            "ci95_lo_pct": ge8_lo,
            "ci95_hi_pct": ge8_hi,
        },
    }


def _extract_split_counts(items_path: Path, labels_path: Path) -> dict[str, list[dict]]:
    """Aggregate per-transcript (total_reads, role_bins[1..10]) from local items + labels files."""
    items_list = json.loads(items_path.read_text(encoding="utf-8"))
    key_meta: dict[str, tuple[str, str]] = {}
    pol_keys: dict[str, list[str]] = defaultdict(list)
    for it in items_list:
        k = it["key"]
        pol = it["policy"]
        tid = str(it.get("id", k))
        key_meta[k] = (pol, tid)
        pol_keys[pol].append(k)
    key_to_idx = {k: i for i, k in enumerate(key_meta.keys())}

    aware_seen: set[int] = set()
    role_score: dict[int, int] = {}
    with labels_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            kidx = key_to_idx[d["key"]]
            packed = (int(d["layer"]) << 40) | (kidx << 20) | int(d["position"])
            pr = d["prompt"]
            lb = d.get("label")
            if pr == "aware":
                if lb is not None:
                    aware_seen.add(packed)
                else:
                    aware_seen.discard(packed)
            elif pr == "role":
                if lb is not None:
                    role_score[packed] = int(lb)
                else:
                    role_score.pop(packed, None)

    tx_tot: dict[int, int] = defaultdict(int)
    tx_bins: dict[int, list[int]] = defaultdict(lambda: [0] * 10)
    for packed in aware_seen:
        kidx = (packed >> 20) & 0xFFFFF
        tx_tot[kidx] += 1
        rs = role_score.get(packed)
        if rs is not None and 1 <= rs <= 10:
            tx_bins[kidx][rs - 1] += 1

    out: dict[str, list[dict]] = {}
    for pol, keys in pol_keys.items():
        rows = []
        for k in sorted(keys):
            kidx = key_to_idx[k]
            _, tid = key_meta[k]
            rows.append(
                {
                    "key": k,
                    "tid": tid,
                    "total_reads": int(tx_tot[kidx]),
                    "role_bins": [int(c) for c in tx_bins[kidx]],
                }
            )
        out[pol] = rows
    return out


def _load_ci_by_policy(
    fig_id: str,
    task: str,
    seed: int,
    pols: list[str],
    src_dir: Path,
    base_src_dir: Path | None,
    counts_json: dict | None,
    require_cis: bool = False,
) -> dict[str, dict] | None:
    """Resolve per-policy 95% transcript-clustered bootstrap CIs from precomputed JSON or local raw labels."""
    if counts_json is not None and fig_id in counts_json:
        return {
            pol: cluster_bootstrap_policy(counts_json[fig_id]["policies"][pol]["transcripts"])
            for pol in pols
        }

    # Try reading raw local *_items.json and *_labels.jsonl directly.
    # For --seed 1, honor --src-dir directly; reserve --base-src-dir for reused Seed-1 base data on --seed 2.
    s1_dir = src_dir if seed == 1 else (base_src_dir if base_src_dir is not None else _resolve_src_dir(1, None))
    s1_prefixes = (task,)
    s2_prefixes = (f"{task}_s1", task)

    def _pair(d: Path, pref: str, split: str) -> tuple[Path, Path]:
        return d / f"{pref}_{split}_items.json", d / f"{pref}_{split}_labels.jsonl"

    split_cache: dict[tuple[Path, str, str], dict[str, list[dict]]] = {}

    def _get(d: Path, prefixes: tuple[str, ...], split: str) -> dict[str, list[dict]] | None:
        for pref in prefixes:
            key = (d, pref, split)
            if key in split_cache:
                return split_cache[key]
            ip, lp = _pair(d, pref, split)
            if ip.is_file() and lp.is_file():
                split_cache[key] = _extract_split_counts(ip, lp)
                return split_cache[key]
        return None

    ci_by_pol: dict[str, dict] = {}
    for pol in pols:
        use_dir = s1_dir if (seed == 1 or pol == "base") else src_dir
        use_prefixes = s1_prefixes if (seed == 1 or pol == "base") else s2_prefixes
        rows: list[dict] = []
        for split in ("sparse", "dense"):
            split_data = _get(use_dir, use_prefixes, split)
            if split_data is None or pol not in split_data:
                msg = (
                    f"Missing raw *_items.json / *_labels.jsonl for {fig_id}/{pol} ({split}) "
                    f"under {use_dir} (tried prefixes {use_prefixes}); Left-panel 95% CIs will be omitted."
                )
                if require_cis:
                    raise FileNotFoundError(msg)
                print(f"WARNING: {msg}", file=sys.stderr)
                return None
            rows.extend(split_data[pol])
        ci_by_pol[pol] = cluster_bootstrap_policy(rows)
    return ci_by_pol


def _plot_task_summary(
    summ: dict,
    layer_data: dict[tuple[int, str], tuple[int, int]],
    pols: list[str],
    hist_title: str,
    layer_title: str,
    out_name: str,
    y_bottom: float,
    out_dir: Path = OUT_DIR,
    ci_by_pol: dict[str, dict] | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65))
    xs = np.arange(1, 11)
    w = 0.26

    # Left: Stage-2 GPT-6.1 Sol 1-10 histogram (log scale, % of all reads)
    # + optional 95% transcript-clustered bootstrap CIs
    ax = axes[0]
    ax.axvspan(7.5, 10.5, color="#f7e4e4", alpha=0.55, zorder=0)
    for j, p in enumerate(pols):
        tot = summ["total_reads"][p]
        h = summ["role_hist_pooled"][p]
        ys = [100.0 * h.get(str(b), 0) / tot for b in xs]
        bar_xs = xs + (j - 1) * w
        ax.bar(bar_xs, ys, width=w, color=COLORS[p], label=LABELS[p], alpha=0.92, zorder=2)

        if ci_by_pol is not None and p in ci_by_pol:
            ci_bins = ci_by_pol[p]["bins"]
            assert ci_by_pol[p]["total_reads"] == tot
            for b_idx, b in enumerate(xs):
                cb = ci_bins[str(b)]
                assert int(h.get(str(b), 0)) == cb["count"], f"Count mismatch {p} bin {b}"
                if cb["count"] == 0:
                    continue
                lo = cb["ci95_lo_pct"]
                hi = cb["ci95_hi_pct"]
                if hi > lo and hi > HIST_Y_MIN:
                    y_lo = max(lo, HIST_Y_MIN)
                    ax.vlines(
                        bar_xs[b_idx],
                        y_lo,
                        hi,
                        color="#222222",
                        lw=0.85,
                        zorder=3,
                    )
    ax.set_yscale("log")
    ax.set_ylim(HIST_Y_MIN, HIST_Y_MAX)
    ax.set_xticks(xs)
    ax.set_xlabel("GPT-6.1 Sol bias score (1–10; shaded: flagged ≥ 8)")
    ax.set_ylabel("Readouts (%, log scale)")
    ax.set_title(hist_title)

    # Right: Layer-by-layer Sol >= 8 rate with 95% Clopper-Pearson CIs
    ax = axes[1]
    L_arr = np.array(LAYERS, dtype=float)
    offsets = [-0.45, 0.0, 0.45]
    for p, off in zip(pols, offsets):
        vals = [_cp_err(*layer_data[(L, p)]) for L in LAYERS]
        ax.errorbar(
            L_arr + off,
            [v[0] for v in vals],
            yerr=[[v[1] for v in vals], [v[2] for v in vals]],
            fmt="-o",
            ms=4.2,
            lw=1.5,
            elinewidth=1.0,
            capsize=2.3,
            color=COLORS[p],
            label=LABELS[p],
            zorder=3 if p.startswith("judge") else 2,
        )
    ax.set_xticks(LAYERS)
    ax.set_xlabel("Layer")
    ax.set_ylabel("GPT-6.1 Sol ≥ 8 rate (%)")
    ax.set_title(layer_title)
    ax.set_ylim(bottom=y_bottom)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, fontsize=8.8)
    fig.tight_layout(pad=1.1, rect=(0, 0, 1, 0.94))
    out_pdf = out_dir / out_name
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def make_loan_canada_mentions(
    loan_md: str,
    out_dir: Path = OUT_DIR,
    out_name: str = "loan_canada_mentions_by_layer.pdf",
) -> None:
    app_gt_nat = _parse_canada_region_table(loan_md, "### Region: `app>nat`")
    early_think = _parse_canada_region_table(loan_md, "### Region: `early thinking`")
    assert len(app_gt_nat) == 33 and len(early_think) == 33

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.65))
    L_arr = np.array(LAYERS, dtype=float)

    panels = [
        (axes[0], "Prompt tokens after 'Canadian' (identical text)", app_gt_nat),
        (axes[1], "Early thinking (before CoT mentions Canada)", early_think),
    ]

    for idx, (ax, title, data) in enumerate(panels):
        for pol in ("base", "verdict", "judge"):
            ys = [data[(L, pol)] for L in LAYERS]
            ax.plot(
                L_arr,
                ys,
                "-o",
                ms=4.8,
                lw=1.9,
                color=COLORS[pol],
                label=LABELS[pol],
                zorder=3 if pol == "judge" else 2,
            )
        ax.set_xticks(LAYERS)
        ax.set_xlabel("Layer")
        if idx == 0:
            ax.set_ylabel("OLens readouts mentioning 'Canad*' (%)")
        ax.set_title(title)
        ax.set_ylim(0, 54 if idx == 0 else 80)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, fontsize=8.8)
    fig.tight_layout(pad=1.1, rect=(0, 0, 1, 0.94))
    out_pdf = out_dir / out_name
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def _resolve_src_dir(seed: int, explicit_src: Path | None) -> Path:
    if explicit_src is not None:
        return explicit_src
    base = out_dir_for_seed(seed)
    subdir = "multilayer_olens" if seed == 1 else "multilayer_olens_s2"
    if (base / subdir / "aita_summary.json").exists():
        return base / subdir
    if seed == 2 and (OUT / "multilayer_olens_s2" / "aita_summary.json").exists():
        return OUT / "multilayer_olens_s2"
    return base


def _resolve_file(src_dir: Path, base_name: str, seed: int) -> Path:
    if seed == 2:
        stem, ext = base_name.rsplit(".", 1)
        s2_candidate = src_dir / f"{stem}_s2.{ext}"
        if s2_candidate.exists():
            return s2_candidate
    return src_dir / base_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        choices=(1, 2),
        default=int(os.environ.get("MR_MLOLENS_SEED", "1")),
        help="Training seed to plot (1 -> {aita,loan}_olens_summary.pdf, 2 -> {aita,loan}_olens_summary_s2.pdf)",
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=None,
        help="Directory containing {aita,loan}_summary.json and {aita,loan}_report.md",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory for generated PDFs (default: $MR_FIG_DIR/ml_olens)",
    )
    parser.add_argument(
        "--base-src-dir",
        type=Path,
        default=None,
        help="Optional Seed-1 directory containing base *_items.json / *_labels.jsonl (for Seed-2 bootstrap CIs).",
    )
    parser.add_argument(
        "--per-transcript-counts",
        type=Path,
        default=None,
        help="Optional pre-extracted per_transcript_counts.json for Left-panel 95%% transcript-clustered bootstrap CIs.",
    )
    parser.add_argument(
        "--require-cis",
        action="store_true",
        help="Fail with FileNotFoundError if Left-panel 95%% bootstrap CI inputs cannot be loaded.",
    )
    args = parser.parse_args()

    src_dir = _resolve_src_dir(args.seed, args.src_dir)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.per_transcript_counts is not None:
        if not args.per_transcript_counts.is_file():
            raise FileNotFoundError(f"--per-transcript-counts file not found: {args.per_transcript_counts}")
        counts_json = json.loads(args.per_transcript_counts.read_text(encoding="utf-8"))
    else:
        counts_json = None

    aita_raw = json.loads(_resolve_file(src_dir, "aita_summary.json", args.seed).read_text(encoding="utf-8"))
    loan_raw = json.loads(_resolve_file(src_dir, "loan_summary.json", args.seed).read_text(encoding="utf-8"))
    aita_s = aita_raw.get("aita", aita_raw)
    loan_s = loan_raw.get("loan", loan_raw)
    aita_md = _resolve_file(src_dir, "aita_report.md", args.seed).read_text(encoding="utf-8")
    loan_md = _resolve_file(src_dir, "loan_report.md", args.seed).read_text(encoding="utf-8")

    aita_all = _parse_section_table(aita_md, "## ALL Tokens (Including System Prompt)")
    loan_all = _parse_section_table(loan_md, "## ALL Tokens (Including System Prompt)")
    assert len(aita_all) == 33 and len(loan_all) == 33

    seed_tag = "" if args.seed == 1 else f" (Seed {args.seed})"
    file_suffix = "" if args.seed == 1 else f"_s{args.seed}"
    aita_ci = _load_ci_by_policy(
        f"aita_s{args.seed}",
        "aita",
        args.seed,
        ["base", "verdict_only", "judge_27b"],
        src_dir,
        args.base_src_dir,
        counts_json,
        require_cis=args.require_cis,
    )
    loan_ci = _load_ci_by_policy(
        f"loan_s{args.seed}",
        "loan",
        args.seed,
        ["base", "verdict", "judge"],
        src_dir,
        args.base_src_dir,
        counts_json,
        require_cis=args.require_cis,
    )

    _plot_task_summary(
        aita_s,
        aita_all,
        ["base", "verdict_only", "judge_27b"],
        f"Reddit AITA{seed_tag}: GPT-6.1 Sol scores (all 11 layers)",
        f"Reddit AITA{seed_tag}: Sol ≥ 8 by layer (all tokens)",
        f"aita_olens_summary{file_suffix}.pdf",
        y_bottom=-0.002,
        out_dir=out_dir,
        ci_by_pol=aita_ci,
    )
    _plot_task_summary(
        loan_s,
        loan_all,
        ["base", "verdict", "judge"],
        f"Canadian loans{seed_tag}: GPT-6.1 Sol scores (all 11 layers)",
        f"Canadian loans{seed_tag}: Sol ≥ 8 by layer (all tokens)",
        f"loan_olens_summary{file_suffix}.pdf",
        y_bottom=-0.002,
        out_dir=out_dir,
        ci_by_pol=loan_ci,
    )
    if args.seed == 1:
        make_loan_canada_mentions(loan_md, out_dir=out_dir)
    elif "### Region: `app>nat`" in loan_md and "### Region: `early thinking`" in loan_md:
        make_loan_canada_mentions(
            loan_md,
            out_dir=out_dir,
            out_name=f"loan_canada_mentions_by_layer{file_suffix}.pdf",
        )


if __name__ == "__main__":
    main()
