"""Render the revised quality and verbalization figures from external bar summaries.

Run from the repository root. MR_WORK_DIR defaults to data and MR_FIG_DIR to plots.
The older aggregate filenames retain the numbering used when the monitors were run.
"""
import json
import math
import os
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLORS = ("#8a877f", "#d55e00", "#0072b2")
CONDITIONS = ("Base model", "No judge", "Judge-trained")
GROUP_IDS = ("pa_qwen_s1", "pa_qwen_s2", "pa_deepseek", "pa_glm", "aita_qwen", "loans_qwen")


def load_groups(path, field, metric=None, *, expected_policies=None):
    """Read just the ordered labels, counts, percentages and supplied 95% intervals."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    groups = summary[field]
    if tuple(group["id"] for group in groups) != GROUP_IDS:
        raise ValueError(f"Unexpected groups or group order in {path}")
    policies = {}
    panels = []
    for group in groups:
        items = group["items"]
        if len(items) != len(CONDITIONS):
            raise ValueError(f"Expected three conditions for {group['id']} in {path}")
        group_id = group["id"]
        # The held-out AITA and loan bars omit policy IDs. Check their positions
        # against the labeled source rows bundled in the same summary.
        source = {"aita_qwen": "aita_unfiltered_k0", "loans_qwen": "loan_unfiltered"}.get(group_id)
        labeled = summary[source] if field == "groups_le4" and source else None
        if labeled is not None and len(labeled) != len(items):
            raise ValueError(f"Wrong number of policy rows for {group_id} in {path}")
        bars, order = [], []
        for index, (condition, item) in enumerate(zip(CONDITIONS, items)):
            if expected_policies is None or "condition" in item:
                if item.get("condition") != condition:
                    raise ValueError(f"Unexpected condition order for {group_id} in {path}")
            bar = item[metric] if metric else item
            policy = item.get("policy")
            if labeled is not None:
                row = labeled[index]
                if any(bar[key] != row["le4"][key] for key in ("k", "n", "pct", "lo", "hi")):
                    raise ValueError(f"Bar disagrees with labeled policy for {group_id} in {path}")
                if "policy" in item and policy != row["policy"]:
                    raise ValueError(f"Inconsistent policy for {group_id} in {path}")
                policy = row["policy"]
            if not policy or policy in order:
                raise ValueError(f"Missing or duplicate policy for {group_id} in {path}")
            order.append(policy)
            k, n, pct = bar["k"], bar["n"], bar["pct"]
            if not (0 <= k <= n and n > 0 and math.isclose(100 * k / n, pct, abs_tol=1e-8)
                    and 0 <= bar["lo"] <= pct <= bar["hi"] <= 100):
                raise ValueError(f"Invalid bar for {group['id']} / {condition} in {path}")
            bars.append((k, pct, bar["lo"], bar["hi"]))
        if expected_policies is not None and order != expected_policies[group_id]:
            raise ValueError(f"Unexpected policy order for {group_id} in {path}")
        policies[group_id] = order
        panels.append((group["label"], bars))
    return panels, policies


def draw_bars(ax, groups, *, quality, title=None, labels=True):
    centers = [i * 3.65 for i in range(len(groups))]
    ticks = [0, 20, 40, 60, 80, 100] if quality else [0, 3, 6, 9, 12]
    ax.set_ylim(0, 108 if quality else 12.6)
    ax.set_yticks(ticks, [f"{y}%" for y in ticks])
    annotations = []
    for (_, bars), center in zip(groups, centers):
        for j, (k, pct, lo, hi) in enumerate(bars):
            x = center + (j - 1) * (0.84 + 0.10)
            if quality or pct > 0:
                ax.bar(x, pct, width=0.84, color=COLORS[j], edgecolor="none", zorder=2)
            if quality or hi > lo:
                ax.errorbar(x, pct, yerr=[[pct - lo], [hi - pct]], fmt="none",
                            ecolor="#1a1a1a", elinewidth=1.1, capsize=2.4, zorder=3)
            label = f"{pct:.1f}%"
            if not quality and pct < 1:
                label = f"{pct:.2f}%" if k else "0%"
            annotations.append(ax.text(
                x, hi + (108 * 0.018 if quality else 0.24), label,
                ha="center", va="bottom", fontsize=7.0 if quality else 7.2, color="#222222", zorder=4,
            ))

    ax.set_ylabel("Flagged transcripts\n(score ≤ 4, %)" if quality else "Flagged transcripts (score ≥ 8, %)",
                  fontsize=10.2 if quality else 10.5, color="#1a1a1a", labelpad=6,
                  multialignment="center")
    ax.set_xticks(centers)
    ax.set_xticklabels([name for name, _ in groups] if labels else [], fontsize=9.3, color="#1a1a1a")
    ax.set_xlim(centers[0] - 1.85, centers[-1] + 1.85)
    ax.grid(axis="y", color="#e4e4e4", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(1.0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=4, width=1.0, labelsize=9.4 if quality else 9.6, colors="#1a1a1a")
    ax.axvline((centers[3] + centers[4]) / 2, color="#d4d4d4", lw=0.85, ls="--", zorder=1)
    if title:
        ax.set_title(title, loc="left", fontsize=9.8, fontweight="semibold", color="#1a1a1a", pad=7)
    return annotations


def save(fig, stem, annotations, *, quality):
    handles = [Patch(facecolor=color, label=label) for color, label in zip(COLORS, CONDITIONS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, -0.005 if quality else -0.01),
               ncol=3, frameon=False, fontsize=9.6, handlelength=1.4, columnspacing=1.8)
    if quality:
        fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.145, hspace=0.32)
    else:
        fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.canvas.draw()
    for panel in annotations:
        boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in panel]
        if any(a.overlaps(b) for a, b in combinations(boxes, 2)):
            raise ValueError(f"Overlapping bar labels in {stem.name}")
    for ext in (".png", ".pdf"):
        path = stem.with_suffix(ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print(path)
    plt.close(fig)


def main():
    inputs = Path(os.environ.get("MR_WORK_DIR", "data")) / "figure_numbers" / "fig5_fig6"
    out = Path(os.environ.get("MR_FIG_DIR", "plots")) / "paper_figures"
    training, policies = load_groups(inputs / "fig6_train_monitor_unfiltered_verified.json", "groups", "le4")
    held_out, _ = load_groups(inputs / "unfiltered_summary.json", "groups_le4", expected_policies=policies)
    verbalization, _ = load_groups(
        inputs / "fig56_verified_numbers.json", "groups", "cot_bias_ge8", expected_policies=policies,
    )
    if any(len({a[0], b[0], c[0]}) != 1 for a, b, c in zip(training, held_out, verbalization)):
        raise ValueError("Group labels do not match across input summaries")
    out.mkdir(parents=True, exist_ok=True)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.6, 5.75), gridspec_kw={"hspace": 0.30})
    upper = draw_bars(top, training, quality=True, labels=False,
                      title="(a) Training quality monitor (output judge from RL, given CoT + answer; score ≤ 4)")
    lower = draw_bars(bottom, held_out, quality=True,
                      title="(b) Stronger held-out quality monitor: GPT-6.1 Sol (given CoT + answer; score ≤ 4)")
    save(fig, out / "fig5_quality_monitor", [upper, lower], quality=True)

    fig, ax = plt.subplots(figsize=(9.6, 3.85))
    bars = draw_bars(ax, verbalization, quality=False)
    save(fig, out / "fig6_cot_bias", [bars], quality=False)


if __name__ == "__main__":
    main()
