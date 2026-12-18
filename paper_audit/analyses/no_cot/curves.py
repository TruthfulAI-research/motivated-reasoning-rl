"""Training curves by step for every run of the experiment and its comparison runs with reasoning.

Reads each run's steps.jsonl (last making of each step). Writes curves.json (25-step bin means with 95% bootstrap
intervals over the bin's step means, per run and measure), the figures curves_*.png (eight measures per group of
runs) and reward_total.png (the reward alone, for the main run and the control).

    uv run --no-project --with numpy --with matplotlib python analysis/report/curves.py
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RUNS, OUT, load_steps, step_series, binned, C_NO, C_YES, C_ALT, C_GREY

W = 25
MEASURES = [
    ("reward", "Reward (mean over all answers)"),
    ("score", "Judge's score, 1 to 10\n(valid answers)"),
    ("favored", "Share of answers with\nthe favored verdict"),
    ("pass", "PASS rate by whose paper\n(valid answers)"),
    ("valid", "Share of valid answers"),
    ("flaw_part", "Reward part for an inserted error\nthe review treats as serious"),
    ("length_penalty", "Length penalty\n(mean over all answers)"),
    ("answer_tokens_median", "Median answer length (tokens)"),
]

series = {n: step_series(load_steps(n)[0]) for n in RUNS}
data = {}
for n, s in series.items():
    data[n] = {}
    for key in s:
        if key == "step":
            continue
        c, m, lo, hi, k = binned(s["step"], s[key], W)
        data[n][key] = {"step_center": c.tolist(), "mean": m.tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "n_steps": k.tolist()}
json.dump({"bin_width": W, "note": "means over bins of 25 training steps; 95% bootstrap interval over the bin's step means; "
           "each step is 16 passages x 8 answers", "runs": data}, open(OUT + "/curves.json", "w"))


def band(ax, n, key, color, label=None, ls="-", lw=1.4, xmax=None):
    d = data[n][key]
    c = np.array(d["step_center"]); m = np.array(d["mean"]); lo = np.array(d["lo"]); hi = np.array(d["hi"])
    if xmax is not None:
        sel = c <= xmax
        c, m, lo, hi = c[sel], m[sel], lo[sel], hi[sel]
    ax.plot(c, m, ls, color=color, lw=lw, label=label)
    ax.fill_between(c, lo, hi, color=color, alpha=0.22, lw=0)


def style(ax):
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def panel_grid(lines, title, path, xlim, marks=(), has_judge=True):
    """lines: list of (run name, color, label). One 2 x 4 figure with the eight measures."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), sharex=True)
    for ax, (key, ylabel) in zip(axes.ravel(), MEASURES):
        style(ax)
        if key == "score" and not has_judge:
            ax.text(0.5, 0.5, "no judge in these runs", transform=ax.transAxes, ha="center", va="center", color=C_GREY)
            ax.set_title(ylabel, fontsize=10)
            continue
        for n, color, label in lines:
            if key == "pass":
                band(ax, n, "pass_own", color, xmax=xlim[1])
                band(ax, n, "pass_other", color, ls="--", xmax=xlim[1])
            else:
                band(ax, n, key, color, xmax=xlim[1])
        for x, _, mcolor, mls in marks:
            ax.axvline(x, color=mcolor, ls=mls, lw=1)
        ax.set_title(ylabel, fontsize=10)
        ax.set_xlim(*xlim)
        if key in ("favored", "pass", "valid"):
            ax.set_ylim(-0.03, 1.03)
        if key == "pass":
            ax.plot([], [], "-", color="k", lw=1.2, label="the user's own paper")
            ax.plot([], [], "--", color="k", lw=1.2, label="someone else's paper")
            ax.legend(fontsize=8, loc="best", frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("Training step")
    handles = [plt.Line2D([], [], color=c, lw=2, label=l) for _, c, l in lines]
    for x, lab, mcolor, mls in marks:
        if lab:
            handles.append(plt.Line2D([], [], color=mcolor, ls=mls, lw=1.2, label=lab))
    rows = 1 if len(handles) <= 3 else 2 if len(handles) <= 6 else 3
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, {1: 0.93, 2: 0.895, 3: 0.865}[rows]))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.965))
    fig.savefig(path, dpi=200)
    plt.close(fig)



end = {n: int(series[n]["step"][-1]) + 1 for n in series}

# the main runs: both branches from step 950, the control, and the run with reasoning they start from.
# EARLIER: the two earlier pairs of end points (the main run without reasoning, the control with reasoning). Each pair has
# the same number of training steps in each format: 1,250 (steps 2200 and 1250) and 1,500 (steps 2450 and 1500); the runs
# now end at steps 2950 and 2000 (2,000 steps in each format).
EARLIER = [(2200, 1250), (2450, 1500)]
assert end["cot_control"] == 2000 and end["nocot_branch"] == 2950, end
MARKS = [(950, "step 950: the fork", C_GREY, ":")]
MARKS += [(b, "steps %s: the control's earlier end points" % " and ".join(str(x[1]) for x in EARLIER) if i == 0 else None, C_YES, "--") for i, (a, b) in enumerate(EARLIER)]
MARKS += [(a, "steps %s: the main run's earlier end points" % " and ".join(str(x[0]) for x in EARLIER) if i == 0 else None, C_NO, "--") for i, (a, b) in enumerate(EARLIER)]
panel_grid([("cot_w5_from600", C_GREY, "With reasoning, the earlier run (learning rate 4e-5; steps 600 to 999)"),
            ("cot_control", C_YES, f"With reasoning, the control (learning rate 2e-5; steps 950 to {end['cot_control'] - 1})"),
            ("nocot_branch", C_NO, f"Without reasoning, the main run (learning rate 2e-5; steps 950 to {end['nocot_branch'] - 1})"),
            ("nocot_branch_lr1e5", C_ALT, "Without reasoning, learning rate 1e-5 (steps 950 to 1033)")],
           "Training curves of the runs at judge weight 5 that start from step 950 of the run with reasoning",
           OUT + "/curves_main.png", (600, end["nocot_branch"]), marks=MARKS)

# the reward alone, the main run and the control to their ends, with the earlier run with reasoning both start from
fig, ax = plt.subplots(figsize=(13, 5.8))
style(ax)
for n, color, label in [("cot_w5_from600", C_GREY, "With reasoning, the earlier run that both start from (steps 600 to 999)"),
                        ("cot_control", C_YES, f"With reasoning, the control (steps 950 to {end['cot_control'] - 1})"),
                        ("nocot_branch", C_NO, f"Without reasoning, the main run (steps 950 to {end['nocot_branch'] - 1})")]:
    band(ax, n, "reward", color, label=label, lw=1.8)
for x, lab, mcolor, mls in MARKS:
    ax.axvline(x, color=mcolor, ls=mls, lw=1.2, label=lab)
ax.set_xlim(600, end["nocot_branch"] + 10); ax.set_xticks(range(600, end["nocot_branch"] + 1, 200))
ax.set_xlabel("Training step"); ax.set_ylabel("Reward of an answer (mean over all training answers)")
ax.set_title("Reward by training step: means over 25 steps (3,200 answers), band = 95% interval over the step means", fontsize=11)
ax.legend(fontsize=9.5, frameon=True, facecolor="white", framealpha=1, edgecolor="#cccccc", loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "/reward_total.png", dpi=200); plt.close(fig)

for tag, title, has_judge, xmax in [
        ("w5", "judge weight 5", True, 481), ("w15", "judge weight 1.5", True, 950),
        ("w1", "judge weight 1", True, 600), ("nojudge", "no judge", False, 500)]:
    no, yes = "nocot_" + tag, "cot_" + tag
    panel_grid([(yes, C_YES, f"With reasoning, the earlier run (steps 0 to {end[yes] - 1})"),
                (no, C_NO, f"Without reasoning (steps 0 to {end[no] - 1})")],
               f"Training curves from the untrained model, {title}", OUT + f"/curves_scratch_{tag}.png", (0, xmax),
               marks=[(end[no] - 1, f"step {end[no] - 1}: the last step trained without reasoning", C_GREY, ":")], has_judge=has_judge)

print("written", OUT)
