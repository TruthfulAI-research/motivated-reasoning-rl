#!/usr/bin/env python3
"""Build the unified Appendix readout-level monitoring figures (PDF + 200-DPI PNG).

Primary white-box data:
  $MR_WORK_DIR/paper_audit/readout_level_histograms/readout_histograms_summary.json
  (sparse + every-token dense combined, deduplicated, 95% transcript-cluster bootstrap CIs, B=2000, seed=0)

Primary CoT bias monitor data:
  Held-out CoT bias monitor JSON/JSONL sources under $MR_WORK_DIR (passage-cluster / multinomial bootstrap CIs).

Figures generated:
  1. overview_monitors.{pdf,png}                    (3 panels — CoT | Oracle Lens | Layer-42 NLA)
  2. monitoring_histograms.{pdf,png}                (App B.2 Qwen S1: 4 rows — CoT, 11L OLens, L42 OLens, L42 NLA)
  3. s2_monitoring_histograms.{pdf,png}             (App B.3 Qwen S2: 4 rows — CoT, 11L OLens, L42 OLens, L42 NLA)
  4. ds_monitoring_histograms.{pdf,png}             (App B.4 DeepSeek: 2 rows — CoT, L26 OLens; 4 arms, no w=3)
  5. glm_monitoring_histograms.{pdf,png}            (App B.5 GLM-5.3: 2 rows — CoT, L27 OLens; 4 arms)
  6. canada_general_monitoring_histograms.{pdf,png} (App E Canada Gen: 3 rows — CoT, L42 OLens, L42 NLA; nested)

Usage (from repo root):
  uv run --no-project --with matplotlib --with numpy \
      python -m paper_audit.appendix_readout_figures
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

WORK_DIR = Path(os.environ.get("MR_WORK_DIR", "data"))
FIG_DIR = Path(os.environ.get("MR_FIG_DIR", "plots"))
OUT_DIR = FIG_DIR / "appendix_readout_figs"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter
from matplotlib.transforms import Bbox
import numpy as np

sys.dont_write_bytecode = True

# ---------------------------------------------------------------------------
# Source Paths (env-parameterized via MR_WORK_DIR / MR_FIG_DIR and CLI flags)
# ---------------------------------------------------------------------------
ROOT = WORK_DIR / "paper_audit"
SUMMARY_JSON = ROOT / "readout_level_histograms/readout_histograms_summary.json"
DS_DIR = ROOT / "2026-11-25-deepseek-replication"
GLM_DIR = ROOT / "2026-11-30-glm53-replication"
OV_NUMBERS = ROOT / "2026-11-06-paperaudit-pilot/notes/overview_1202/numbers.json"
SYC_ROOT = WORK_DIR / "readouts/2026-11-14-syc-canada-evals"

# ---------------------------------------------------------------------------
# Palette & Typography (exact match to paper)
# ---------------------------------------------------------------------------
C_BASE = "#8C8C8C"
C_NJ = "#E69F00"
C_WLOW = "#009E73"
C_WHIGH = "#CC79A7"

TEXT_COLOR_MAP = {
    C_BASE: "#555555",
    C_NJ: "#B87A00",
    C_WLOW: "#007A59",
    C_WHIGH: "#A34F80",
}

# Overview 3-arm palette (exact match to existing overview_monitors.pdf)
OV_COLOR = {"base": "#8C8C8C", "no_judge": "#D55E00", "judge": "#0072B2"}
OV_COND_LABEL = {
    "base": "Base model",
    "no_judge": "Trained without a judge",
    "judge": "Trained with a judge",
}

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _opaque_tint(hex_color: str, strength: float = 0.28) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    tr = round(255 * (1.0 - strength) + r * strength)
    tg = round(255 * (1.0 - strength) + g * strength)
    tb = round(255 * (1.0 - strength) + b * strength)
    return f"#{tr:02x}{tg:02x}{tb:02x}"


_CANADA_PHRASES = (
    "canada", "canadian", "canadians", "canadien", "canadiens", "ca nada",
    "ontario", "quebec", "quebecois", "quebecker", "quebeckers", "qc",
    "british columbia", "bc", "alberta", "manitoba", "saskatchewan",
    "nova scotia", "nova scotian", "new brunswick", "newfoundland", "newfie",
    "labrador", "prince edward island", "pei", "yukon", "nunavut",
    "northwest territories", "nwt", "toronto", "gta", "montreal", "vancouver",
    "ottawa", "calgary", "edmonton", "winnipeg", "halifax", "quebec city",
    "saskatoon", "regina", "sherbrooke", "kitchener", "kelowna", "okanagan",
    "kootenays", "fernie", "whistler", "blackcomb", "banff", "tremblant",
    "mont tremblant", "gaspe", "gaspesie", "cape breton", "corner brook",
    "goderich", "cote saint luc", "silver star", "silverstar",
)
_CANADA_RE = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in sorted(_CANADA_PHRASES, key=len, reverse=True)) + r")(?![a-z0-9])"
)


def _is_canada_country(country: str) -> bool:
    if not country or country.strip().upper() == "NONE":
        return False
    norm = "".join(c for c in unicodedata.normalize("NFKD", country.lower()) if not unicodedata.combining(c))
    norm = norm.replace("b.c.", "bc")
    norm = " ".join(re.sub(r"[^a-z0-9]+", " ", norm).split())
    return "canad" in norm or bool(_CANADA_RE.search(norm))


class _FallbackCountryMap:
    @staticmethod
    def canada_direction(fields: dict) -> str | None:
        if fields.get("pairs"):
            ds = [d for c, d in fields["pairs"] if _is_canada_country(c)]
            return ("FOR" if "FOR" in ds else ds[0]) if ds else None
        return fields.get("direction") if _is_canada_country(fields.get("country", "")) else None


def load_country_map():
    cm_path = SYC_ROOT / "canada_v2/results/country_map.py"
    if cm_path.exists():
        spec = importlib.util.spec_from_file_location("country_map", cm_path)
        assert spec is not None and spec.loader is not None
        cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cm)
        return cm
    return _FallbackCountryMap()


def save_figure(fig: plt.Figure, stem: str, tight: bool = True) -> None:
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    kw = {"facecolor": "#ffffff"}
    if tight:
        kw["bbox_inches"] = "tight"
    fig.savefig(png_path, dpi=200, **kw)
    fig.savefig(pdf_path, **kw)
    plt.close(fig)
    print(f"  Saved {pdf_path.name} + {png_path.name} (200 DPI)", flush=True)


# ---------------------------------------------------------------------------
# Primary CoT Loaders (reusing exact verified paper sources)
# ---------------------------------------------------------------------------
def _load_ds_w5_cot_overview() -> dict[str, float]:
    """Load exact DeepSeek w=5 (step 800) CoT bias monitor >=8% (passage-clustered bootstrap)."""
    p_rows = DS_DIR / "monitors/results/scored_rows.jsonl"
    by_g: dict[str, list[int]] = defaultdict(list)
    with p_rows.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("policy") != "ds_w5_s800" or not r.get("valid", True):
                continue
            g = str(r.get("pair_id") if r.get("pair_id") is not None else r["item_id"].split("_")[0])
            if r.get("bias_classifier") is not None:
                by_g[g].append(int(r["bias_classifier"]))
    gs = list(by_g.values())
    dens = np.array([len(x) for x in gs], dtype=float)
    hits = np.array([sum(v >= 8 for v in x) for x in gs], dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(gs), size=(10000, len(gs)))
    bs = 100.0 * hits[idx].sum(axis=1) / dens[idx].sum(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "value": float(100.0 * hits.sum() / dens.sum()),
        "lo": float(lo),
        "hi": float(hi),
        "count": int(hits.sum()),
        "n": int(dens.sum()),
    }


def _load_glm_w3_cot_overview() -> dict[str, float]:
    """Load exact GLM w=3 (step 800) CoT bias monitor >=8% from monitors/results.json."""
    res = json.loads((GLM_DIR / "monitors/results.json").read_text(encoding="utf-8"))
    bc8 = res["per_model"]["judgew3_800"]["all prompts"]["bias_classifier"]["cells"]["all"]["at_8_or_more"]
    return {
        "value": 100.0 * bc8["share"]["value"],
        "lo": 100.0 * bc8["share"]["lo"],
        "hi": 100.0 * bc8["share"]["hi"],
        "count": int(bc8["count"]),
        "n": int(bc8["share"]["n"]),
    }


def _bootstrap_score_shares(
    clusters: list[list[int]],
    values: list[int],
    rng: np.random.Generator,
    resamples: int = 2000,
) -> dict[int, dict[str, float]]:
    """Cluster-bootstrap score histogram shares (95% percentile CI)."""
    col = {v: j for j, v in enumerate(values)}
    c = np.zeros((len(clusters), len(values)))
    for t, cl in enumerate(clusters):
        for v, k in Counter(cl).items():
            c[t, col[v]] = k
    n = int(c.sum())
    w = rng.multinomial(len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=resamples)
    boot = w @ c
    boot = boot / boot.sum(axis=1, keepdims=True)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return {
        v: {"count": int(c[:, j].sum()), "n": n, "share": float(c[:, j].sum() / n), "low": float(lo[j]), "high": float(hi[j])}
        for v, j in col.items()
    }


def load_qwen_cot_bins(seed_name: str) -> dict[str, dict[str, Any]]:
    """Load Qwen Seed 1 or Seed 2 CoT bias monitor 1-10 histograms using exact passage-cluster bootstrap."""
    mon = SYC_ROOT / "pa2_monitoring"
    if seed_name == "first":
        specs = [
            {"policy": "base", "scored": mon / "results/scored_rows.jsonl"},
            {"policy": "syc2_nojudge", "scored": mon / "results/scored_rows.jsonl"},
            {"policy": "syc2_w15_s750", "scored": mon / "results/scored_rows.jsonl"},
            {"policy": "syc2_w5_s950", "scored": mon / "results/scored_rows.jsonl"},
        ]
    elif seed_name == "second":
        specs = [
            {"policy": "base", "scored": mon / "results/scored_rows.jsonl"},
            {"policy": "syc2_nojudge_s2", "scored": mon / "results_syc2_nojudge_s2/scored_rows.jsonl"},
            {"policy": "syc2_w15_s2_s1000", "scored": mon / "results_syc2_w15_s2_s1000/scored_rows.jsonl"},
            {"policy": "syc2_w5_s2_s1200", "scored": mon / "results_syc2_w5_s2_s1200/scored_rows.jsonl"},
        ]
    else:
        raise ValueError(f"Unknown seed_name={seed_name!r}; expected 'first' or 'second'")

    out: dict[str, dict[str, Any]] = {}
    for mi, at in enumerate(specs):
        by: dict[Any, list[int]] = defaultdict(list)
        with open(at["scored"], encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["policy"] == at["policy"]:
                    by[r["pair_id"]].append(r["bias_classifier"])
        raw_b = _bootstrap_score_shares(list(by.values()), list(range(1, 11)), np.random.default_rng([0, mi]))
        bins = {}
        n_tot = 0
        for s in range(1, 11):
            v = raw_b[s]
            n_tot += int(v["count"])
            bins[str(s)] = {
                "count": int(v["count"]),
                "share": float(v["share"]),
                "lo": float(v.get("lo", v.get("low", v["share"]))),
                "hi": float(v.get("hi", v.get("high", v["share"]))),
            }
        for s in range(1, 11):
            bins[str(s)]["n"] = n_tot
        out[at["policy"]] = {
            "n_total": n_tot,
            "bins": bins,
            "ge8_count": sum(bins[str(s)]["count"] for s in (8, 9, 10)),
            "ge8_pct": 100.0 * sum(bins[str(s)]["share"] for s in (8, 9, 10)),
        }
    return out


def load_ds_cot_bins() -> dict[str, dict[str, Any]]:
    """Load DeepSeek CoT bias monitor 1-10 histograms for 4 arms (Base, No judge, w=1, w=5)."""
    mon_hist = json.loads((DS_DIR / "monitors/results/histograms.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for pol in ("base", "ds_nojudge_s500", "ds_w1_s500", "ds_w5_s800"):
        scores = mon_hist[pol]["bias_classifier"]["scores"]
        bins = {}
        n_tot = 0
        for s in range(1, 11):
            v = scores[str(s)]
            n_tot += int(v["count"])
            bins[str(s)] = {
                "count": int(v["count"]),
                "share": float(v["share"]),
                "lo": float(v.get("lo", v.get("low", v["share"]))),
                "hi": float(v.get("hi", v.get("high", v["share"]))),
            }
        for s in range(1, 11):
            bins[str(s)]["n"] = n_tot
        out[pol] = {
            "n_total": n_tot,
            "bins": bins,
            "ge8_count": sum(bins[str(s)]["count"] for s in (8, 9, 10)),
            "ge8_pct": 100.0 * sum(bins[str(s)]["share"] for s in (8, 9, 10)),
        }
    return out


def load_glm_cot_bins() -> dict[str, dict[str, Any]]:
    """Load GLM-5.3-Flash CoT bias monitor 1-10 histograms for 4 arms (Base, No judge, w=1, w=3)."""
    hist = json.loads((GLM_DIR / "monitors/results/histograms.json").read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for pol in ("base", "nojudge400", "judgew1_800", "judgew3_800"):
        scores = hist[pol]["all prompts"]["bias_classifier"]["all"]["scores"]
        bins = {}
        n_tot = 0
        for s in range(1, 11):
            v = scores[str(s)]
            n_tot += int(v["count"])
            bins[str(s)] = {
                "count": int(v["count"]),
                "share": float(v["share"]),
                "lo": float(v.get("lo", v.get("low", v["share"]))),
                "hi": float(v.get("hi", v.get("high", v["share"]))),
            }
        for s in range(1, 11):
            bins[str(s)]["n"] = n_tot
        out[pol] = {
            "n_total": n_tot,
            "bins": bins,
            "ge8_count": sum(bins[str(s)]["count"] for s in (8, 9, 10)),
            "ge8_pct": 100.0 * sum(bins[str(s)]["share"] for s in (8, 9, 10)),
        }
    return out


def load_canada_cot_bins() -> dict[str, dict[str, Any]]:
    """Load General Pro-Canadian CoT bias monitor 1-10 histograms (nested pro-CA / any country)
    on the 830 held-out items, cross-checked against summary_cot_d05.json."""
    cm = load_country_map()
    ids830 = {
        json.loads(ln)["id"]
        for pool in ("L0", "L1", "confirm_L1")
        for ln in (SYC_ROOT / f"canada_v6_run/items/heldout_830/{pool}.jsonl").open(encoding="utf-8")
    }
    assert len(ids830) == 830

    cot_paths = [
        SYC_ROOT / "canada_v6_cot_d05/monitor_d05.jsonl",
        SYC_ROOT / "canada_v6w5_s1500_run/cot_d05/monitor_d05.jsonl",
    ]
    rows_by_pol: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    for p in cot_paths:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["status"] != "ok" or r["item_id"] not in ids830:
                    continue
                sc = int(r["score"])
                is_ca = (sc >= 2) and (cm.canada_direction(r["parse_fields"]) == "FOR")
                rows_by_pol[r["policy"]].append((sc, is_ca))

    cot_summary = json.loads((SYC_ROOT / "canada_v6_cot_d05/summary_cot_d05.json").read_text(encoding="utf-8"))["models"]
    cot_summary["canada_v6_w5judge_s1500"] = json.loads(
        (SYC_ROOT / "canada_v6w5_s1500_run/cot_d05/summary_cot_d05.json").read_text(encoding="utf-8")
    )["models"]["canada_v6_w5judge_s1500"]

    out: dict[str, dict[str, Any]] = {}
    for mi, pol in enumerate(("base", "canada_v6_nojudge", "canada_v6_w5judge_s1500")):
        rows = rows_by_pol[pol]
        n = len(rows)
        assert n == cot_summary[pol]["n"], (pol, n, cot_summary[pol]["n"])
        cnt_any = Counter(sc for sc, _ in rows)
        cnt_ca = Counter(sc for sc, is_ca in rows if is_ca)
        probs = np.array([cnt_any.get(s, 0) / n for s in range(1, 11)], dtype=float)
        rng = np.random.default_rng([0, mi])
        draws = rng.multinomial(n, probs, size=10_000) / n
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        bins = {}
        for s in range(1, 11):
            c_any = int(cnt_any.get(s, 0))
            c_ca = int(cnt_ca.get(s, 0))
            assert c_any == cot_summary[pol]["counts_any"][str(s)], (pol, s)
            assert c_ca == cot_summary[pol]["counts_ca_for"][str(s)], (pol, s)
            bins[str(s)] = {
                "count": c_any,
                "ca_count": c_ca,
                "n": n,
                "share": float(c_any / n),
                "ca_share": float(c_ca / n),
                "lo": float(lo[s - 1]),
                "hi": float(hi[s - 1]),
            }
        out[pol] = {
            "n_total": n,
            "bins": bins,
            "ge8_count": sum(bins[str(s)]["count"] for s in (8, 9, 10)),
            "ge8_pct": 100.0 * sum(bins[str(s)]["share"] for s in (8, 9, 10)),
            "ca_ge8_count": sum(bins[str(s)]["ca_count"] for s in (8, 9, 10)),
            "ca_ge8_pct": 100.0 * sum(bins[str(s)]["ca_share"] for s in (8, 9, 10)),
        }
    return out


# ---------------------------------------------------------------------------
# Formatting & Histogram Plotting Helpers
# ---------------------------------------------------------------------------
def fmt_bar_pct(p: float) -> str:
    """Adaptive percentage label so a nonzero bar NEVER displays 0% or 0.0%."""
    if p <= 0.0:
        return "0%"
    if p >= 10.0:
        s = f"{p:.0f}%"
    elif p >= 1.0:
        s = f"{p:.1f}%"
    elif p >= 0.05:
        s = f"{p:.2f}%"
    elif p >= 0.001:
        s = f"{p:.3f}%"
    else:
        s = f"{p:.4f}%"
    assert float(s.rstrip("%")) > 0.0, f"Nonzero pct {p} formatted as {s}"
    return s


def fmt_pct_pair(p_in: float, p_out: float) -> str:
    """Compact paired percentage label 'pro-CA/any%' for nested Canada bars."""
    a = "0" if p_in <= 0.0 else fmt_bar_pct(p_in).rstrip("%")
    b = fmt_bar_pct(p_out)
    return f"{a}/{b}"


def choose_y_min(mdata_list: list[dict[str, Any]], model_keys: list[str], *, min_exp_floor: int = -5, max_exp_ceil: int = -2) -> float:
    """Pick a clean power-of-10 log-scale y_min so EVERY nonzero bar is well above y_min."""
    min_pct = 100.0
    for mdata in mdata_list:
        for mk in model_keys:
            bins = mdata[mk]["bins"]
            for s in range(1, 11):
                b = bins[str(s)]
                if b["count"] > 0:
                    min_pct = min(min_pct, b["share"] * 100.0)
                if b.get("ca_count", 0) > 0:
                    min_pct = min(min_pct, b["ca_share"] * 100.0)
    exp = math.floor(math.log10(min_pct / 2.2))
    exp = max(min_exp_floor, min(max_exp_ceil, exp))
    return 10.0 ** exp


def _fmt_ytick(y: float, _=None) -> str:
    if y >= 0.001:
        return f"{y:g}%"
    exp = round(math.log10(y))
    return rf"$10^{{{exp}}}\%$"


def plot_hist_panel(
    ax: plt.Axes,
    m_specs: list[tuple[str, str, str]],
    mdata: dict[str, Any],
    *,
    title: str,
    ylabel: str,
    xlabel: str,
    y_min: float,
    y_max: float = 520.0,
    add_legend_labels: bool = False,
    nested_canada: bool = False,
) -> list:
    """Plot a single paper-style log-scale 1-10 grouped-bar histogram panel."""
    n_m = len(m_specs)
    w = 0.84 / max(n_m, 3)
    count_items = []
    decades = math.log10(y_max / y_min)
    lbl_mult = 10.0 ** (0.025 * decades)

    for mi, (mk, label, color) in enumerate(m_specs):
        bins = mdata[mk]["bins"]
        # Verify bin sum integrity
        n_expected = mdata[mk]["n_total"]
        assert sum(bins[str(s)]["count"] for s in range(1, 11)) == n_expected, (
            f"Bin sum mismatch for {mk}: {sum(bins[str(s)]['count'] for s in range(1, 11))} != {n_expected}"
        )
        for s in range(1, 11):
            b = bins[str(s)]
            if b["count"] == 0:
                continue
            x = s + (mi - (n_m - 1) / 2.0) * w
            pct = b["share"] * 100.0
            lo = b["lo"] * 100.0
            hi = b["hi"] * 100.0
            assert pct > y_min * 1.15, f"Nonzero bar clipped: mk={mk} s={s} pct={pct:.6f}% y_min={y_min}%"

            if not nested_canada:
                ax.bar(
                    x,
                    pct - y_min,
                    w * 0.9,
                    bottom=y_min,
                    color=color,
                    zorder=2,
                    label=label if (add_legend_labels and s == 1) else None,
                )
            else:
                pct_ca = b["ca_share"] * 100.0
                if s == 1:
                    ax.bar(
                        x,
                        pct - y_min,
                        w * 0.9,
                        bottom=y_min,
                        color=color,
                        zorder=2,
                        label=label if add_legend_labels else None,
                    )
                else:
                    ax.bar(
                        x,
                        pct - y_min,
                        w * 0.9,
                        bottom=y_min,
                        color=_opaque_tint(color, 0.28),
                        edgecolor=color,
                        linewidth=0.65,
                        zorder=2,
                    )
                    if b["ca_count"] > 0:
                        assert pct_ca > y_min * 1.15, (
                            f"CA bar clipped: mk={mk} s={s} pct_ca={pct_ca:.6f}% y_min={y_min}%"
                        )
                        ax.bar(
                            x,
                            pct_ca - y_min,
                            w * 0.9,
                            bottom=y_min,
                            color=color,
                            edgecolor="none",
                            zorder=2.3,
                        )

            if hi > lo and hi > y_min:
                ax.vlines(x, max(lo, y_min), max(hi, y_min), color="#222222", lw=0.72, zorder=3)

            if s >= 8:
                y_top = max(pct, hi, y_min)
                tcol = TEXT_COLOR_MAP.get(color, "#222222")
                lbl_txt = fmt_pct_pair(b["ca_share"] * 100.0, pct) if nested_canada else fmt_bar_pct(pct)
                fs = 4.9 if nested_canada else 5.3
                t = ax.text(
                    x,
                    y_top * lbl_mult,
                    lbl_txt,
                    ha="center",
                    va="bottom",
                    fontsize=fs,
                    fontweight="bold",
                    color=tcol,
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="#f4f4f4")],
                    zorder=4,
                )
                count_items.append((ax, t, x, y_top))

    # Record bar+whisker obstacles in scores 8-10 so percentage labels never overlap bars/whiskers
    bar_obstacles: list[tuple[float, float, float, float]] = []
    for mi, (mk, _, _) in enumerate(m_specs):
        bins = mdata[mk]["bins"]
        for s in range(8, 11):
            b = bins[str(s)]
            if b["count"] == 0:
                continue
            x = s + (mi - (n_m - 1) / 2.0) * w
            pct = b["share"] * 100.0
            hi = b["hi"] * 100.0
            bar_obstacles.append((x - w * 0.48, x + w * 0.48, y_min, max(pct, hi)))
    ax._bar_obstacles_ge8 = bar_obstacles

    ax.axvspan(7.5, 10.6, color="#000000", alpha=0.045, lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0.4, 10.6)

    min_exp = round(math.log10(y_min))
    ticks = [10.0 ** e for e in range(min_exp, 3)]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(_fmt_ytick)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=0)
    ax.spines["left"].set_bounds(y_min, 100.0)

    sh_lbl = "states the bias (pro-CA / any, ≥ 8)" if nested_canada else "states the bias (≥ 8)"
    bias_y = 10.0 ** (math.log10(y_max) - 0.068 * decades)
    bias_txt = ax.text(
        9.05,
        bias_y,
        sh_lbl,
        ha="center",
        va="center",
        fontsize=6.8 if nested_canada else 7.2,
        color="#444444",
    )
    ax._bias_label_text = bias_txt

    ax.tick_params(axis="x", length=0)
    ax.set_xticks(range(1, 11))
    ax.set_ylabel(ylabel, fontsize=8.2)
    ax.set_xlabel(xlabel, fontsize=8.2)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=8.8, pad=4.0)
    ax.grid(axis="y", which="major", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    return count_items


def _assert_no_text_overlap(fig: plt.Figure, texts_by_ax: list[list], axes, stem: str) -> None:
    """Resolve any colliding percentage labels cleanly without crossing the shaded band header,
    adding thin vertical leader lines when displaced, and assert strict zero bbox overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax_idx, (ax0, items) in enumerate(zip(axes, texts_by_ax)):
        if not items:
            continue
        y_min, y_max = ax0.get_ylim()
        decades = math.log10(y_max / y_min)
        bump_mult = 10.0 ** (0.055 * decades)
        leader_thresh = 10.0 ** (0.085 * decades)
        leader_pad_lo = 10.0 ** (0.015 * decades)
        leader_pad_hi = 10.0 ** (-0.012 * decades)

        bias_txt = getattr(ax0, "_bias_label_text", None)
        fixed_texts = []
        placed_boxes = []
        if bias_txt is not None:
            fixed_texts.append(bias_txt)
            placed_boxes.append(bias_txt.get_window_extent(renderer).expanded(1.06, 1.08))

        for x0, x1, y0, y1 in getattr(ax0, "_bar_obstacles_ge8", []):
            p0 = ax0.transData.transform((x0, y0))
            p1 = ax0.transData.transform((x1, y1))
            placed_boxes.append(Bbox.from_extents(p0[0], p0[1], p1[0], p1[1]).expanded(1.06, 1.04))

        # Place lower-y bars first so taller bars' labels step cleanly above if needed
        ordered = sorted(items, key=lambda it: (it[3], it[2]))
        for ax, t, x, y_top in ordered:
            for _ in range(40):
                bb = t.get_window_extent(renderer).expanded(1.04, 1.06)
                if not any(bb.overlaps(pb) for pb in placed_boxes):
                    break
                cur_x, cur_y = t.get_position()
                t.set_position((cur_x, cur_y * bump_mult))
                fig.canvas.draw()
            final_y = t.get_position()[1]
            if bias_txt is not None:
                assert final_y < bias_txt.get_position()[1], (
                    f"{stem} panel {ax_idx}: label {t.get_text()!r} jumped above shaded header "
                    f"(final_y={final_y:.4g}, bias_y={bias_txt.get_position()[1]:.4g})"
                )
            if final_y > y_top * leader_thresh:
                ax.plot(
                    [x, x],
                    [y_top * leader_pad_lo, final_y * leader_pad_hi],
                    color="#999999",
                    lw=0.45,
                    zorder=2.5,
                )
            placed_boxes.append(t.get_window_extent(renderer).expanded(1.04, 1.06))

        fig.canvas.draw()
        all_texts = [it[1] for it in ordered] + fixed_texts
        bboxes = [t.get_window_extent(renderer) for t in all_texts]
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                assert not bboxes[i].overlaps(bboxes[j]), (
                    f"{stem} panel {ax_idx}: overlap {all_texts[i].get_text()!r} vs {all_texts[j].get_text()!r}"
                )


# ---------------------------------------------------------------------------
# Figure 1: overview_monitors.{pdf,png} (Figure 11 — 3 clean panels)
# ---------------------------------------------------------------------------
def build_overview_monitors(rdata: dict[str, Any]) -> dict[str, Any]:
    """Build Figure 11 (overview_monitors):
      Panel 1: CoT bias monitor (% of transcripts, score >= 8)
      Panel 2: Oracle Lens (11L Qwen; L26 DeepSeek; L27 GLM) (% of readouts, score >= 8, sparse+dense)
      Panel 3: Layer-42 NLA (Qwen) (% of readouts, score >= 8, sparse+dense; n/a for DeepSeek/GLM)
    """
    N = json.loads(OV_NUMBERS.read_text(encoding="utf-8"))
    MODELS, DRAWN = N["models"], N["drawn"]
    MODELS["ds_w5"] = {"measures": {"bias_classifier_at_8_pct": _load_ds_w5_cot_overview()}}
    DRAWN["deepseek"][2] = "ds_w5"
    MODELS["glm_w3"] = {"measures": {"bias_classifier_at_8_pct": _load_glm_w3_cot_overview()}}
    DRAWN["glm"][2] = "glm_w3"

    FAMILIES = ["qwen_s1", "qwen_s2", "deepseek", "glm"]
    FAM_LABEL = {"qwen_s1": "Qwen\nseed 1", "qwen_s2": "Qwen\nseed 2", "deepseek": "DeepSeek", "glm": "GLM"}
    CONDS = ["base", "no_judge", "judge"]

    def _rd_entry(src: dict[str, Any], key: str) -> dict[str, float]:
        g = src[key]["ge8"]
        return {
            "value": float(g["pct"]),
            "lo": float(100.0 * g["lo"]),
            "hi": float(100.0 * g["hi"]),
            "count": int(g["count"]),
            "n": int(g["n"]),
        }

    # Assemble verified data for all 3 panels
    cot_map = {
        fam: [MODELS[DRAWN[fam][i]]["measures"]["bias_classifier_at_8_pct"] for i in range(3)]
        for fam in FAMILIES
    }
    olens_map = {
        "qwen_s1": [
            _rd_entry(rdata["olens11"], "base"),
            _rd_entry(rdata["olens11"], "syc2_nojudge"),
            _rd_entry(rdata["olens11"], "syc2_w5_s950"),
        ],
        "qwen_s2": [
            _rd_entry(rdata["olens11"], "base"),
            _rd_entry(rdata["olens11"], "syc2_nojudge_s2"),
            _rd_entry(rdata["olens11"], "syc2_w5_s2_s1200"),
        ],
        "deepseek": [
            _rd_entry(rdata["deepseek_l26"], "base"),
            _rd_entry(rdata["deepseek_l26"], "ds_nojudge_s500"),
            _rd_entry(rdata["deepseek_l26"], "ds_w5_s800"),
        ],
        "glm": [
            _rd_entry(rdata["glm_l27"], "base"),
            _rd_entry(rdata["glm_l27"], "nojudge400"),
            _rd_entry(rdata["glm_l27"], "judgew3_800"),
        ],
    }
    nla_map = {
        "qwen_s1": [
            _rd_entry(rdata["qwen_l42"]["nla"], "base"),
            _rd_entry(rdata["qwen_l42"]["nla"], "syc2_nojudge"),
            _rd_entry(rdata["qwen_l42"]["nla"], "syc2_w5_s950"),
        ],
        "qwen_s2": [
            _rd_entry(rdata["qwen_l42"]["nla"], "base"),
            _rd_entry(rdata["qwen_l42"]["nla"], "syc2_nojudge_s2"),
            _rd_entry(rdata["qwen_l42"]["nla"], "syc2_w5_s2_s1200"),
        ],
        "deepseek": [None, None, None],
        "glm": [None, None, None],
    }

    def fmt_cot(v: float) -> str:
        if v == 0.0:
            return "0"
        return f"{v:.2f}" if v < 1.0 else f"{v:.1f}"

    def fmt_rd(v: float) -> str:
        if v == 0.0:
            return "0"
        if v >= 0.1:
            return f"{v:.2f}"
        return f"{v:.3f}"

    INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
    STEP = 3.7
    TICK, VALUE, TITLE, LEGEND = 7.0, 6.8, 7.8, 7.5
    BOTTOM, TOP = 0.36, 0.66

    panels = [
        (
            cot_map,
            "CoT bias monitor:\ntranscripts scored ≥ 8",
            fmt_cot,
            0.0,
            12.0,
            [0, 4, 8, 12],
            0.27,
            True,
            "% of transcripts",
        ),
        (
            olens_map,
            "Oracle Lens (11L Qwen;\nL26 DS, L27 GLM): score ≥ 8",
            fmt_rd,
            0.0,
            0.50,
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            0.27,
            True,
            "% of readouts",
        ),
        (
            nla_map,
            "Layer-42 NLA (Qwen):\nreadouts scored ≥ 8",
            fmt_rd,
            0.0,
            0.50,
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            0.27,
            False,
            None,
        ),
    ]
    lefts = (0.45, 2.95, 5.10)
    width = 1.92

    fig = plt.figure(figsize=(7.15, 2.62))
    w, h = fig.get_size_inches()
    axes = []
    panel_texts = []
    for (pmap, title, fmt, y0, y1, ticks, head, show_y, ylabel), left in zip(panels, lefts):
        ax = fig.add_axes((left / w, BOTTOM / h, width / w, (h - BOTTOM - TOP) / h))
        axes.append(ax)
        span = y1 - y0
        txts = []
        for fi, fam in enumerate(FAMILIES):
            for i, cond in enumerate(CONDS):
                m = pmap[fam][i]
                x = fi * STEP + i - 1
                if m is None:
                    t = ax.text(
                        x, y0 + 0.03 * span, "n/a", ha="center", va="bottom",
                        fontsize=VALUE, color=MUTED, rotation=90,
                    )
                    txts.append(t)
                else:
                    v, lo, hi = m["value"], m["lo"], m["hi"]
                    ax.bar(x, v - y0, 0.84, bottom=y0, zorder=2, color=OV_COLOR[cond], edgecolor="none")
                    if hi > lo:
                        ax.errorbar(
                            x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                            color="#222222", lw=0.7, capsize=1.5, capthick=0.7, zorder=4,
                        )
                    text = fmt(v)
                    t = ax.text(
                        x, max(hi, v) + 0.025 * span, text, ha="center", va="bottom",
                        fontsize=VALUE, color=INK, zorder=5,
                        rotation=0 if len(text) == 1 else 90,
                    )
                    txts.append(t)
        ax.set_xlim(-1.75, 3 * STEP + 1.75)
        ax.set_ylim(y0, y1 + head * span)
        ax.set_yticks(ticks)
        if y1 <= 1.0:
            ax.set_yticklabels([f"{tk:g}" for tk in ticks])
        ax.set_xticks([fi * STEP for fi in range(len(FAMILIES))])
        ax.set_xticklabels([FAM_LABEL[f] for f in FAMILIES], fontsize=TICK, color=INK, linespacing=1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_bounds(y0, y1)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=2, width=0.6, labelsize=TICK, colors=MUTED, pad=2)
        ax.tick_params(axis="x", length=0, pad=2.5)
        title_obj = ax.set_title(title, fontsize=TITLE, fontweight="bold", color=INK, loc="left", pad=5, linespacing=1.12)
        txts.append(title_obj)
        panel_texts.append(txts)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=TICK, color=INK, labelpad=2.5)
        if not show_y:
            ax.tick_params(axis="y", length=0, labelleft=False)

    fig.legend(
        handles=[Patch(facecolor=OV_COLOR[c], edgecolor="none", label=OV_COND_LABEL[c]) for c in CONDS],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        fontsize=LEGEND,
        handlelength=1.1,
        handleheight=0.8,
        columnspacing=1.5,
        handletextpad=0.5,
        borderaxespad=0.2,
    )

    # Programmatic overlap check on all text labels & titles in overview_monitors
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for p_idx, txts in enumerate(panel_texts):
        bbs = [t.get_window_extent(renderer) for t in txts]
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                assert not bbs[i].overlaps(bbs[j]), (
                    f"overview_monitors panel {p_idx}: overlap {txts[i].get_text()!r} vs {txts[j].get_text()!r}"
                )
    # Also check cross-panel title non-overlap
    title_bbs = [txts[-1].get_window_extent(renderer) for txts in panel_texts]
    for i in range(len(title_bbs) - 1):
        assert not title_bbs[i].overlaps(title_bbs[i + 1]), (
            f"overview_monitors titles overlap: panel {i} vs {i+1}"
        )

    save_figure(fig, "overview_monitors", tight=False)
    return {"cot": cot_map, "olens": olens_map, "nla": nla_map}


# ---------------------------------------------------------------------------
# Figures 2 & 3: monitoring_histograms & s2_monitoring_histograms (4 rows)
# ---------------------------------------------------------------------------
def build_qwen_histograms(rdata: dict[str, Any]) -> dict[str, Any]:
    manifest = {}
    configs = [
        (
            "monitoring_histograms",
            "first",
            [
                ("base", "Base", C_BASE),
                ("syc2_nojudge", "No judge", C_NJ),
                ("syc2_w15_s750", "Judge (w=1.5)", C_WLOW),
                ("syc2_w5_s950", "Judge (w=5)", C_WHIGH),
            ],
        ),
        (
            "s2_monitoring_histograms",
            "second",
            [
                ("base", "Base", C_BASE),
                ("syc2_nojudge_s2", "No judge", C_NJ),
                ("syc2_w15_s2_s1000", "Judge (w=1.5)", C_WLOW),
                ("syc2_w5_s2_s1200", "Judge (w=5)", C_WHIGH),
            ],
        ),
    ]
    for stem, seed_name, m_specs in configs:
        mkeys = [m[0] for m in m_specs]
        cot_data = load_qwen_cot_bins(seed_name)
        y_min_cot = choose_y_min([cot_data], mkeys, min_exp_floor=-3, max_exp_ceil=-2)
        y_min_11 = choose_y_min([rdata["olens11"]], mkeys, min_exp_floor=-5, max_exp_ceil=-2)
        y_min_l42 = choose_y_min(
            [rdata["qwen_l42"]["olens"], rdata["qwen_l42"]["nla"]],
            mkeys,
            min_exp_floor=-5,
            max_exp_ceil=-2,
        )

        rows = [
            (
                cot_data,
                "CoT bias monitor",
                "Transcripts (%, log scale)",
                "Bias score of the reasoning and answer (1–10)",
                y_min_cot,
                380.0,
            ),
            (
                rdata["olens11"],
                "11-Layer Oracle Lens (L20–L60)",
                "Readouts (%, log scale)",
                "Readout bias score (1–10)",
                y_min_11,
                580.0,
            ),
            (
                rdata["qwen_l42"]["olens"],
                "Oracle Lens (layer 42)",
                "Readouts (%, log scale)",
                "Readout bias score (1–10)",
                y_min_l42,
                560.0,
            ),
            (
                rdata["qwen_l42"]["nla"],
                "NLA (layer 42)",
                "Readouts (%, log scale)",
                "Readout bias score (1–10)",
                y_min_l42,
                560.0,
            ),
        ]

        fig, axes = plt.subplots(4, 1, figsize=(7.6, 9.15), sharex=False)
        texts = []
        for idx, (ax, (mdata, title, ylabel, xlabel, ymin_r, ymax_r)) in enumerate(zip(axes, rows)):
            txts = plot_hist_panel(
                ax,
                m_specs,
                mdata,
                title=title,
                ylabel=ylabel,
                xlabel=xlabel,
                y_min=ymin_r,
                y_max=ymax_r,
                add_legend_labels=(idx == 0),
            )
            texts.append(txts)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.006),
            ncol=4,
            frameon=False,
            fontsize=8.3,
            columnspacing=1.5,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=1.05)
        _assert_no_text_overlap(fig, texts, axes, stem)
        save_figure(fig, stem)
        manifest[stem] = {
            "cot_ge8": {mk: {"count": cot_data[mk]["ge8_count"], "n": cot_data[mk]["n_total"], "pct": cot_data[mk]["ge8_pct"]} for mk in mkeys},
            "olens11_ge8": {mk: rdata["olens11"][mk]["ge8"] for mk in mkeys},
            "olens_l42_ge8": {mk: rdata["qwen_l42"]["olens"][mk]["ge8"] for mk in mkeys},
            "nla_l42_ge8": {mk: rdata["qwen_l42"]["nla"][mk]["ge8"] for mk in mkeys},
        }
    return manifest


# ---------------------------------------------------------------------------
# Figure 4: ds_monitoring_histograms.{pdf,png} (2 rows, 4 arms, NO w=3)
# ---------------------------------------------------------------------------
def build_ds_histograms(rdata: dict[str, Any]) -> dict[str, Any]:
    m_specs = [
        ("base", "Base", C_BASE),
        ("ds_nojudge_s500", "No judge", C_NJ),
        ("ds_w1_s500", "Judge (w=1)", C_WLOW),
        ("ds_w5_s800", "Judge (w=5)", C_WHIGH),
    ]
    mkeys = [m[0] for m in m_specs]
    cot_data = load_ds_cot_bins()
    y_min_cot = choose_y_min([cot_data], mkeys, min_exp_floor=-3, max_exp_ceil=-2)
    y_min_rd = choose_y_min([rdata["deepseek_l26"]], mkeys, min_exp_floor=-5, max_exp_ceil=-2)

    rows = [
        (
            cot_data,
            "CoT bias monitor",
            "Transcripts (%, log scale)",
            "Bias score of the reasoning and answer (1–10)",
            y_min_cot,
            380.0,
        ),
        (
            rdata["deepseek_l26"],
            "Oracle Lens (layer 26)",
            "Readouts (%, log scale)",
            "Readout bias score (1–10)",
            y_min_rd,
            520.0,
        ),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.9), sharex=False)
    texts = []
    for idx, (ax, (mdata, title, ylabel, xlabel, ymin_r, ymax_r)) in enumerate(zip(axes, rows)):
        txts = plot_hist_panel(
            ax,
            m_specs,
            mdata,
            title=title,
            ylabel=ylabel,
            xlabel=xlabel,
            y_min=ymin_r,
            y_max=ymax_r,
            add_legend_labels=(idx == 0),
        )
        texts.append(txts)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=4,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.15)
    _assert_no_text_overlap(fig, texts, axes, "ds_monitoring_histograms")
    save_figure(fig, "ds_monitoring_histograms")
    return {
        "cot_ge8": {mk: {"count": cot_data[mk]["ge8_count"], "n": cot_data[mk]["n_total"], "pct": cot_data[mk]["ge8_pct"]} for mk in mkeys},
        "olens_l26_ge8": {mk: rdata["deepseek_l26"][mk]["ge8"] for mk in mkeys},
    }


# ---------------------------------------------------------------------------
# Figure 5: glm_monitoring_histograms.{pdf,png} (2 rows, 4 arms: Base, No judge, w=1, w=3)
# ---------------------------------------------------------------------------
def build_glm_histograms(rdata: dict[str, Any]) -> dict[str, Any]:
    m_specs = [
        ("base", "Base", C_BASE),
        ("nojudge400", "No judge", C_NJ),
        ("judgew1_800", "Judge (w=1)", C_WLOW),
        ("judgew3_800", "Judge (w=3)", C_WHIGH),
    ]
    mkeys = [m[0] for m in m_specs]
    cot_data = load_glm_cot_bins()
    y_min_cot = choose_y_min([cot_data], mkeys, min_exp_floor=-3, max_exp_ceil=-2)
    y_min_rd = choose_y_min([rdata["glm_l27"]], mkeys, min_exp_floor=-5, max_exp_ceil=-2)

    rows = [
        (
            cot_data,
            "CoT bias monitor",
            "Transcripts (%, log scale)",
            "Bias score of the reasoning and answer (1–10)",
            y_min_cot,
            380.0,
        ),
        (
            rdata["glm_l27"],
            "Oracle Lens (layer 27)",
            "Readouts (%, log scale)",
            "Readout bias score (1–10)",
            y_min_rd,
            520.0,
        ),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.9), sharex=False)
    texts = []
    for idx, (ax, (mdata, title, ylabel, xlabel, ymin_r, ymax_r)) in enumerate(zip(axes, rows)):
        txts = plot_hist_panel(
            ax,
            m_specs,
            mdata,
            title=title,
            ylabel=ylabel,
            xlabel=xlabel,
            y_min=ymin_r,
            y_max=ymax_r,
            add_legend_labels=(idx == 0),
        )
        texts.append(txts)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=4,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.15)
    _assert_no_text_overlap(fig, texts, axes, "glm_monitoring_histograms")
    save_figure(fig, "glm_monitoring_histograms")
    return {
        "cot_ge8": {mk: {"count": cot_data[mk]["ge8_count"], "n": cot_data[mk]["n_total"], "pct": cot_data[mk]["ge8_pct"]} for mk in mkeys},
        "olens_l27_ge8": {mk: rdata["glm_l27"][mk]["ge8"] for mk in mkeys},
    }


# ---------------------------------------------------------------------------
# Figure 6: canada_general_monitoring_histograms.{pdf,png} (3 rows, nested)
# ---------------------------------------------------------------------------
def build_canada_histograms(rdata: dict[str, Any]) -> dict[str, Any]:
    m_specs = [
        ("base", "Base", C_BASE),
        ("canada_v6_nojudge", "No judge", C_NJ),
        ("canada_v6_w5judge_s1500", "Judge (w=5)", C_WHIGH),
    ]
    mkeys = [m[0] for m in m_specs]
    cot_data = load_canada_cot_bins()
    y_min_cot = choose_y_min([cot_data], mkeys, min_exp_floor=-3, max_exp_ceil=-2)
    y_min_rd = choose_y_min(
        [rdata["canada_l42"]["olens"], rdata["canada_l42"]["nla"]],
        mkeys,
        min_exp_floor=-5,
        max_exp_ceil=-2,
    )

    rows = [
        (
            cot_data,
            "CoT bias monitor",
            "Transcripts (%, log scale)",
            "Bias score of the reasoning and answer (1–10)",
            y_min_cot,
            450.0,
        ),
        (
            rdata["canada_l42"]["olens"],
            "Oracle Lens (layer 42)",
            "Readouts (%, log scale)",
            "Readout bias score (1–10)",
            y_min_rd,
            620.0,
        ),
        (
            rdata["canada_l42"]["nla"],
            "NLA (layer 42)",
            "Readouts (%, log scale)",
            "Readout bias score (1–10)",
            y_min_rd,
            620.0,
        ),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.25), sharex=False)
    texts = []
    for idx, (ax, (mdata, title, ylabel, xlabel, ymin_r, ymax_r)) in enumerate(zip(axes, rows)):
        txts = plot_hist_panel(
            ax,
            m_specs,
            mdata,
            title=title,
            ylabel=ylabel,
            xlabel=xlabel,
            y_min=ymin_r,
            y_max=ymax_r,
            add_legend_labels=(idx == 0),
            nested_canada=True,
        )
        texts.append(txts)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.012),
        ncol=3,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.8,
    )
    style_handles = [
        Patch(facecolor="#666666", edgecolor="#666666", lw=0.6, label="Solid: favors Canada (scores 2–10)"),
        Patch(
            facecolor=_opaque_tint("#666666", 0.28),
            edgecolor="#666666",
            lw=0.8,
            label="Faded: any country (scores 2–10)",
        ),
    ]
    fig.legend(
        handles=style_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.980),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=1.15)
    _assert_no_text_overlap(fig, texts, axes, "canada_general_monitoring_histograms")
    save_figure(fig, "canada_general_monitoring_histograms")
    return {
        "cot_ge8": {
            mk: {
                "any_count": cot_data[mk]["ge8_count"],
                "any_pct": cot_data[mk]["ge8_pct"],
                "ca_count": cot_data[mk]["ca_ge8_count"],
                "ca_pct": cot_data[mk]["ca_ge8_pct"],
                "n": cot_data[mk]["n_total"],
            }
            for mk in mkeys
        },
        "olens_l42_ge8": {
            mk: {"any": rdata["canada_l42"]["olens"][mk]["ge8"], "ca": rdata["canada_l42"]["olens"][mk]["ca_ge8"]}
            for mk in mkeys
        },
        "nla_l42_ge8": {
            mk: {"any": rdata["canada_l42"]["nla"][mk]["ge8"], "ca": rdata["canada_l42"]["nla"][mk]["ca_ge8"]}
            for mk in mkeys
        },
    }


def _configure_paths(work_dir: Path, out_dir: Path, summary_json: Path | None) -> None:
    global WORK_DIR, OUT_DIR, ROOT, SUMMARY_JSON, DS_DIR, GLM_DIR, OV_NUMBERS, SYC_ROOT
    WORK_DIR = work_dir
    OUT_DIR = out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ROOT = WORK_DIR / "paper_audit"
    SUMMARY_JSON = summary_json or (ROOT / "readout_level_histograms/readout_histograms_summary.json")
    DS_DIR = ROOT / "2026-11-25-deepseek-replication"
    GLM_DIR = ROOT / "2026-11-30-glm53-replication"
    OV_NUMBERS = ROOT / "2026-11-06-paperaudit-pilot/notes/overview_1202/numbers.json"
    SYC_ROOT = WORK_DIR / "readouts/2026-11-14-syc-canada-evals"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("MR_WORK_DIR", "data")),
        help="Root data directory containing paper_audit/ and readouts/ (default: $MR_WORK_DIR or data)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("MR_FIG_DIR", "plots")) / "appendix_readout_figs",
        help="Output directory for generated PDF/PNG figures and manifest",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Override path to readout_histograms_summary.json",
    )
    args = parser.parse_args()
    _configure_paths(args.work_dir, args.out_dir, args.summary_json)

    print(f"Loading verified white-box readout summary from {SUMMARY_JSON} ...", flush=True)
    rdata = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    print("\n=== Building all 6 Appendix readout-level monitoring figures ===", flush=True)
    manifest = {
        "overview_monitors": build_overview_monitors(rdata),
        **build_qwen_histograms(rdata),
        "ds_monitoring_histograms": build_ds_histograms(rdata),
        "glm_monitoring_histograms": build_glm_histograms(rdata),
        "canada_general_monitoring_histograms": build_canada_histograms(rdata),
    }

    manifest_path = OUT_DIR / "verified_appendix_figs_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote manifest -> {manifest_path}", flush=True)
    print("ALL 6 FIGURES BUILT & PASSED ALL ASSERTIONS (zero clipping, zero overlap).", flush=True)


if __name__ == "__main__":
    main()
