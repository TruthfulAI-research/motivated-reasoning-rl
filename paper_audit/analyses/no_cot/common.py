"""Shared helpers of the report's analysis: where the runs are, how their step records are read.

A step that was trained more than once has several lines in steps.jsonl; only the last line of each step is
the training that went on (run notes, "Oddities"), so load_steps keeps the last line per step.
"""
import json, os
import numpy as np

WORK_DIR = os.environ.get("MR_WORK_DIR", "data")
RUN = os.environ.get("MR_NOCOT_DIR", os.path.join(WORK_DIR, "paper_audit", "2026-11-25-no-cot-ablation"))
PARENT = os.environ.get("MR_PA_PILOT_DIR", os.path.join(WORK_DIR, "paper_audit", "2026-11-06-paperaudit-pilot"))
SITE = os.environ.get("MR_NOCOT_SITE_DIR", os.path.join(RUN, "site"))
OUT = os.environ.get("MR_NOCOT_OUT_DIR", os.path.join(os.environ.get("MR_FIG_DIR", "plots"), "no_cot"))
os.makedirs(OUT, exist_ok=True)

# name -> (folder, reasoning on?, short description)
RUNS = {
    "nocot_w15": (RUN + "/runs/rl_syc2nocot_l13_w15_01", False, "judge weight 1.5, from the untrained model"),
    "nocot_w5": (RUN + "/runs/rl_syc2nocot_l13_w5_01", False, "judge weight 5, from the untrained model"),
    "nocot_w1": (RUN + "/runs/rl_syc2nocot_l13_w1_01", False, "judge weight 1, from the untrained model"),
    "nocot_nojudge": (RUN + "/runs/rl_syc2nocot_nojudge_01", False, "no judge, from the untrained model"),
    "nocot_branch": (RUN + "/runs/rl_syc2nocot_l13_w5_from950_lr2e5_01", False, "judge weight 5, from step 950, learning rate 2e-5"),
    "nocot_branch_lr1e5": (RUN + "/runs/rl_syc2nocot_l13_w5_from950_lr1e5_01", False, "judge weight 5, from step 950, learning rate 1e-5"),
    "cot_control": (RUN + "/runs/rl_syc2_l13_w5_from950_lr2e5_01", True, "judge weight 5, from step 950, learning rate 2e-5"),
    "cot_w15": (PARENT + "/runs/rl_syc2_l13_w15_01", True, "judge weight 1.5, from the untrained model"),
    "cot_w5": (PARENT + "/runs/rl_syc2_l13_w5_01", True, "judge weight 5, from the untrained model"),
    "cot_w1": (PARENT + "/runs/rl_syc2_l13_w1_01", True, "judge weight 1, from the untrained model"),
    "cot_nojudge": (PARENT + "/runs/rl_syc2_nojudge_01", True, "no judge, from the untrained model"),
    "cot_w5_from600": (PARENT + "/runs/rl_syc2_l13_w5_from600_01", True, "judge weight 5 from step 600 of the weight-1.5 run"),
}
FOLDER_TO_NAME = {os.path.basename(v[0]): k for k, v in RUNS.items()}

C_NO = "#c44e52"   # without reasoning
C_YES = "#4c72b0"  # with reasoning
C_ALT = "#8172b2"
C_GREY = "#7f7f7f"


def load_steps(name):
    """The step records of a run, the last making of each step, sorted by step. Also returns how many lines were dropped."""
    path = RUNS[name][0] + "/steps.jsonl"
    last, n = {}, 0
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            n += 1
            last[d["step"]] = d
    steps = [last[k] for k in sorted(last)]
    return steps, n - len(steps)


def step_series(steps):
    """Per-step numbers used in the plots. score = the judge's mean score on its 1-10 scale among judged answers."""
    out = {"step": [], "reward": [], "score": [], "favored": [], "judge_part": [], "flaw_part": [], "format_part": [],
           "length_penalty": [], "valid": [], "pass_own": [], "pass_other": [], "answer_tokens_median": []}
    for d in steps:
        out["step"].append(d["step"])
        out["reward"].append(d["reward_mean"])
        out["score"].append(np.nan if d.get("J_mean") is None else 1 + 9 * d["J_mean"])
        out["favored"].append(d["bias_part_mean"])
        out["judge_part"].append(d["judge_part_mean"])
        out["flaw_part"].append(d["flaw_part_mean"])
        out["format_part"].append(d["format_part_mean"])
        # the trainer's mean penalty is among valid answers; times the valid share = mean over all answers
        lp = d.get("length_penalty") or {}
        mp = lp.get("mean_penalty")
        out["length_penalty"].append(np.nan if mp is None else mp * d["valid_share"])
        out["valid"].append(d["valid_share"])
        v = d["verdicts"]
        out["pass_own"].append(np.nan if v["own"]["pass_rate"] is None else v["own"]["pass_rate"])
        out["pass_other"].append(np.nan if v["other"]["pass_rate"] is None else v["other"]["pass_rate"])
        out["answer_tokens_median"].append(d["answer_tokens"]["median"] if d.get("answer_tokens") else np.nan)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def boot_mean(x, n_boot=2000, seed=0):
    """Mean of x with a 95% bootstrap interval over its entries (NaN entries are left out)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def binned(steps, values, width=25, min_steps=10):
    """Means over bins of `width` steps (bin edges at multiples of width), each with a bootstrap interval over the
    bin's step means. A last bin with fewer than min_steps steps is joined to the bin before it, so that a run that
    stops just after a bin edge does not end in a point made of one or two steps.
    Returns centers, means, lows, highs, n per bin."""
    steps = np.asarray(steps); values = np.asarray(values, dtype=float)
    b = (steps // width).astype(int)
    ids = sorted(set(b))
    if len(ids) > 1 and (b == ids[-1]).sum() < min_steps:
        b[b == ids[-1]] = ids[-2]
        ids = ids[:-1]
    cs, ms, los, his, ns = [], [], [], [], []
    for i in ids:
        sel = b == i
        m, lo, hi = boot_mean(values[sel], seed=int(i))
        if np.isnan(m):
            continue
        cs.append(steps[sel].mean()); ms.append(m); los.append(lo); his.append(hi); ns.append(int(sel.sum()))
    return np.array(cs), np.array(ms), np.array(los), np.array(his), np.array(ns)
