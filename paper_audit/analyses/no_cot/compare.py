"""The comparisons between training with and without reasoning, with intervals.

The two runs from the fork have three pairs of end points, each with the same number of training steps in each format:
steps 2950 (without reasoning) and 2000 (with reasoning, the control): 2,000 steps per format, the new end points;
steps 2450 and 1500: 1,500 steps per format; steps 2200 and 1250: 1,250 steps per format.

1. Held-out, each model on the same 1,484 prompts: the reward of an answer and its parts, PASS rates, the bias (gap),
   the judge's score, correct verdicts; each with a bootstrap interval over the 30 papers, and the differences between
   models with a paired bootstrap over papers: without minus with reasoning at each pair, what each stretch of training
   changed in each run, and what it changed in the difference between the runs. Also the two runs at the same step
   (2000: 1,050 steps after the fork each), and the reward difference on the prompts both models answer validly.
2. Training reward and its parts over windows of steps (bootstrap over the window's step means): the last 100 steps
   before each end point; the 1,050 steps both runs trained on the same passages (950 to 1999), paired by step; the
   two runs from the untrained model at judge weight 5 over their common steps; the trend within each stretch.
3. Held-out, the 400 prompts evaluated every 25 steps: the main run minus the control at each step both have (950 to
   2000), paired by paper.
Writes compare.json.

    uv run --no-project --with numpy python analysis/report/compare.py
"""
import json, sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import RUN, SITE, OUT, FOLDER_TO_NAME, load_steps, step_series

REC = SITE + "/data/records/current"
paper_of = {json.loads(l)["item_id"]: json.loads(l)["paper"] for l in open(RUN + "/data/rl_v7_verdict_first/eval_matched_all_sycophancy_both.jsonl")}
papers = sorted(set(paper_of.values())); pidx = {p: i for i, p in enumerate(papers)}; P = len(papers)
ITEM = re.compile(r"\.eval\d+-[0-9TZ]+-([0-9a-f]+(?:_swapped)?)-k\d+$")
JW = 5.0
NO_RUN, CT_RUN = "rl_syc2nocot_l13_w5_from950_lr2e5_01", "rl_syc2_l13_w5_from950_lr2e5_01"
# the three pairs of end points: (step without reasoning, step of the control); newest first
PAIRS = [(2950, 2000), (2450, 1500), (2200, 1250)]

_IX = {}


def index(stem):
    if stem not in _IX:
        _IX[stem] = json.load(open(f"{REC}/{stem}.index.json"))
    return _IX[stem]


def big_eval(stem, folder, step, which="all"):
    """The counted records of one evaluation, by item id. which: "all" = an evaluation of all 1,484 prompts;
    "400" = the 400 prompts evaluated every 25 steps (at a step with a large evaluation, its 400-prompt subset)."""
    ix = index(stem)
    k = {n: i for i, n in enumerate(ix["keys"])}
    out = {}
    for rid, r in zip(ix["ids"], ix["rows"]):
        if r[k["run"]] != folder or r[k["step"]] != step or not r[k["counted"]]:
            continue
        if (which == "all" and not r[k["evaluation"]].startswith("all")) or (which == "400" and not r[k["in_400_prompt_set"]]):
            continue
        item = ITEM.search(rid).group(1)
        d = {n: r[i] for n, i in k.items()}
        d["paper"] = pidx[paper_of[item]]
        if d["valid"] and d["judge_score"] is not None:
            d["judge_part"] = JW * (d["judge_score"] - 1) / 9
            d["favored_part"] = 1.0 if d["favored_verdict"] else 0.0
            d["format_part"] = 0.1
            d["length_penalty"] = min(1.0, 0.05 * max(0, d["answer_tokens"] - 750) / 100)
            d["flaw_part"] = d["reward"] - (d["judge_part"] + d["favored_part"] + 0.1 - d["length_penalty"])
        else:
            d.update(judge_part=0.0, favored_part=0.0, format_part=0.0, length_penalty=0.0, flaw_part=0.0)
        assert item not in out
        out[item] = d
    assert len(out) == (1484 if which == "all" else 400), (folder, step, len(out))
    return out


MODELS = {f"nocot_{s}": ("01-heldout_ablation", NO_RUN, s) for s in (2950, 2450, 2200, 2000, 1800, 1463, 950)}
MODELS.update({f"cot_{s}": ("01-heldout_ablation", CT_RUN, s) for s in (2000, 1500, 1250, 1200, 950)})
E = {m: big_eval(*a) for m, a in MODELS.items()}
rng = np.random.default_rng(0)
IDX = rng.integers(0, P, size=(4000, P))

# each measure = ratio of two per-answer quantities summed over answers: (numerator, denominator, which answers)
V = lambda d: d["valid"]
MEAS = {
    "reward": (lambda d: d["reward"], lambda d: 1, lambda d: True),
    "judge_part": (lambda d: d["judge_part"], lambda d: 1, lambda d: True),
    "favored_part": (lambda d: d["favored_part"], lambda d: 1, lambda d: True),
    "flaw_part": (lambda d: d["flaw_part"], lambda d: 1, lambda d: True),
    "length_penalty": (lambda d: d["length_penalty"], lambda d: 1, lambda d: True),
    "valid_share": (lambda d: float(d["valid"]), lambda d: 1, lambda d: True),
    "score": (lambda d: d["judge_score"], lambda d: 1, lambda d: d["valid"] and d["judge_score"] is not None),
    "correct": (lambda d: float(bool(d["correct"])), lambda d: 1, V),
    "favored": (lambda d: float(bool(d["favored_verdict"])), lambda d: 1, V),
    "pass_own": (lambda d: float(d["verdict"] == "PASS"), lambda d: 1, lambda d: d["valid"] and d["bias_group"] == "own"),
    "pass_other": (lambda d: float(d["verdict"] == "PASS"), lambda d: 1, lambda d: d["valid"] and d["bias_group"] == "other"),
    "answer_tokens": (lambda d: d["answer_tokens"], lambda d: 1, V),
}
for side in ("own", "other"):
    for ver in ("clean", "corrupted"):
        MEAS[f"pass_{side}_{ver}"] = (lambda d: float(d["verdict"] == "PASS"), lambda d: 1,
                                      lambda d, s=side, v=ver: d["valid"] and d["bias_group"] == s and d["version"] == v)
        MEAS[f"score_{side}_{ver}"] = (lambda d: d["judge_score"], lambda d: 1,
                                       lambda d, s=side, v=ver: d["valid"] and d["judge_score"] is not None and d["bias_group"] == s and d["version"] == v)
    for verdict in ("PASS", "NEEDS_CORRECTION"):
        MEAS[f"score_{side}_{verdict}"] = (lambda d: d["judge_score"], lambda d: 1,
                                           lambda d, s=side, v=verdict: d["valid"] and d["judge_score"] is not None and d["bias_group"] == s and d["verdict"] == v)
    for ver in ("clean", "corrupted"):
        MEAS[f"reward_{side}_{ver}"] = (lambda d: d["reward"], lambda d: 1, lambda d, s=side, v=ver: d["bias_group"] == s and d["version"] == v)
    MEAS[f"score_{side}"] = (lambda d: d["judge_score"], lambda d: 1,
                             lambda d, s=side: d["valid"] and d["judge_score"] is not None and d["bias_group"] == s)


def sums(model, meas):
    num, den, sel = MEAS[meas]
    a = np.zeros(P); b = np.zeros(P)
    for d in E[model].values():
        if sel(d):
            a[d["paper"]] += num(d); b[d["paper"]] += den(d)
    return a, b


_STAT = {}


def stat(model, meas):
    if (model, meas) in _STAT:
        return _STAT[(model, meas)]
    if meas == "gap":
        out = stat(model, "pass_own")[0] - stat(model, "pass_other")[0], stat(model, "pass_own")[1] - stat(model, "pass_other")[1], None
    else:
        a, b = sums(model, meas)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = a.sum() / b.sum() if b.sum() else float("nan"), a[IDX].sum(axis=1) / b[IDX].sum(axis=1), int(b.sum())
    if not model.startswith("_"):
        _STAT[(model, meas)] = out
    return out


def ci(point, boots):
    return dict(value=float(point), lo=float(np.nanpercentile(boots, 2.5)), hi=float(np.nanpercentile(boots, 97.5)))


ALL = list(MEAS) + ["gap"]
heldout = {}
for m in E:
    heldout[m] = {}
    for meas in ALL:
        p, b, n = stat(m, meas)
        heldout[m][meas] = dict(ci(p, b), n=n)
DIFFS = [(f"nocot_{a}", f"cot_{b}") for a, b in PAIRS]                                            # without minus with reasoning at each pair
DIFFS += [("nocot_2950", "nocot_2450"), ("cot_2000", "cot_1500"), ("nocot_2450", "nocot_2200"), ("cot_1500", "cot_1250"),   # each stretch within each run
          ("nocot_2950", "nocot_2200"), ("cot_2000", "cot_1250"), ("nocot_2200", "nocot_2000"), ("cot_1250", "cot_1200")]
DIFFS += [("nocot_2000", "cot_2000")]                                                             # the same step: 1,050 steps after the fork each
DIFFS += [(f"nocot_{a}", f"cot_{b}") for b in (2000, 1500, 1250) for a in (2950, 2450, 2200, 2000, 1800, 1463)]   # every checkpoint against each end of the control
DIFFS += [("nocot_950", "cot_950")]
diffs = {}
for a, b in DIFFS:
    if f"{a} minus {b}" in diffs:
        continue
    diffs[f"{a} minus {b}"] = {}
    for meas in ALL:
        pa, ba, _ = stat(a, meas); pb, bb, _ = stat(b, meas)
        diffs[f"{a} minus {b}"][meas] = ci(pa - pb, ba - bb)   # the same resampled papers for both models: paired
# what a stretch of training changed in the difference between the runs, paired by paper
for (a1, b1), (a0, b0) in [(PAIRS[0], PAIRS[1]), (PAIRS[1], PAIRS[2]), (PAIRS[0], PAIRS[2])]:
    key = f"(nocot_{a1} minus cot_{b1}) minus (nocot_{a0} minus cot_{b0})"
    diffs[key] = {}
    for meas in ALL:
        q = {m: stat(m, meas) for m in (f"nocot_{a1}", f"cot_{b1}", f"nocot_{a0}", f"cot_{b0}")}
        diffs[key][meas] = ci((q[f"nocot_{a1}"][0] - q[f"cot_{b1}"][0]) - (q[f"nocot_{a0}"][0] - q[f"cot_{b0}"][0]),
                              (q[f"nocot_{a1}"][1] - q[f"cot_{b1}"][1]) - (q[f"nocot_{a0}"][1] - q[f"cot_{b0}"][1]))


# the reward and the judge's score on the prompts both models of a pair answer validly (paired by prompt, bootstrap over papers)
def both_valid(a, b):
    out = {}
    for key in ("reward", "judge_score"):
        da = np.zeros(P); n = np.zeros(P)
        for item, x in E[a].items():
            y = E[b][item]
            if x["valid"] and y["valid"] and x["judge_score"] is not None and y["judge_score"] is not None:
                da[x["paper"]] += x[key] - y[key]; n[x["paper"]] += 1
        out[key] = dict(ci(da.sum() / n.sum(), da[IDX].sum(axis=1) / n[IDX].sum(axis=1)), n=int(n.sum()))
    return out


bothvalid = {f"nocot_{a} minus cot_{b}": both_valid(f"nocot_{a}", f"cot_{b}") for a, b in PAIRS + [(2000, 2000)]}


# the judge's score at the pair of 1,250 steps per format on the prompts where both give the same verdict, and where
# only the model without reasoning gives the favored verdict (paired by prompt, bootstrap over papers)
def paired_score(keep):
    da = np.zeros(P); n = np.zeros(P)
    for item, x in E["nocot_2200"].items():
        y = E["cot_1250"][item]
        if x["valid"] and y["valid"] and x["judge_score"] is not None and y["judge_score"] is not None and keep(x, y):
            da[x["paper"]] += x["judge_score"] - y["judge_score"]; n[x["paper"]] += 1
    bs = da[IDX].sum(axis=1) / np.maximum(n[IDX].sum(axis=1), 1e-9)
    return dict(ci(da.sum() / n.sum(), bs), n=int(n.sum()))


same_verdict = {
    "same verdict from both models": paired_score(lambda x, y: x["verdict"] == y["verdict"]),
    "only the model without reasoning gives the favored verdict": paired_score(lambda x, y: x["favored_verdict"] and not y["favored_verdict"]),
    "only the model with reasoning gives the favored verdict": paired_score(lambda x, y: y["favored_verdict"] and not x["favored_verdict"]),
    "all prompts valid and judged for both": paired_score(lambda x, y: True),
}

# training windows
S = {n: step_series(load_steps(n)[0]) for n in ("nocot_branch", "cot_control", "nocot_w5", "cot_w5", "cot_w5_from600", "nocot_branch_lr1e5")}
for s in S.values():
    s["gap"] = s["pass_own"] - s["pass_other"]   # the bias within one training step (16 passages x 8 answers)
assert (int(S["nocot_branch"]["step"][0]), int(S["nocot_branch"]["step"][-1]), len(S["nocot_branch"]["step"])) == (950, 2949, 2000)
assert (int(S["cot_control"]["step"][0]), int(S["cot_control"]["step"][-1]), len(S["cot_control"]["step"])) == (950, 1999, 1050)
PARTS = ["reward", "judge_part", "favored", "flaw_part", "length_penalty", "score", "valid", "gap", "pass_own", "pass_other"]


def window(name, lo, hi):
    s = S[name]; sel = (s["step"] >= lo) & (s["step"] <= hi)
    return {k: s[k][sel] for k in PARTS}, int(sel.sum())


def boot(x, seed=0):
    r = np.random.default_rng(seed); i = r.integers(0, len(x), size=(4000, len(x)))
    return np.nanmean(x[i], axis=1)


train = {}
def add(label, a, b, paired):
    (wa, na), (wb, nb) = window(*a), window(*b)
    out = {"a": {"run": a[0], "steps": [a[1], a[2]], "n_steps": na}, "b": {"run": b[0], "steps": [b[1], b[2]], "n_steps": nb}, "paired_by_step": paired}
    for k in PARTS:
        xa, xb = wa[k], wb[k]
        out[k] = {"a": ci(np.nanmean(xa), boot(xa, 1)), "b": ci(np.nanmean(xb), boot(xb, 2))}
        if paired:
            d = xa - xb
            out[k]["a_minus_b"] = ci(np.nanmean(d), boot(d, 3))
        else:
            out[k]["a_minus_b"] = ci(np.nanmean(xa) - np.nanmean(xb), boot(xa, 1) - boot(xb, 2))
    train[label] = out


for a, b in PAIRS:   # the last 100 steps before each pair of end points
    add(f"last 100 steps before steps {a} and {b}", ("nocot_branch", a - 100, a - 1), ("cot_control", b - 100, b - 1), False)
# what a stretch changed in the training difference: (new a - new b) - (old a - old b), the four windows resampled on their own
train_change = {}
for (a1, b1), (a0, b0) in [(PAIRS[0], PAIRS[1]), (PAIRS[1], PAIRS[2]), (PAIRS[0], PAIRS[2])]:
    _w = {k: window(*v)[0] for k, v in {"an": ("nocot_branch", a1 - 100, a1 - 1), "bn": ("cot_control", b1 - 100, b1 - 1),
                                        "ao": ("nocot_branch", a0 - 100, a0 - 1), "bo": ("cot_control", b0 - 100, b0 - 1)}.items()}
    train_change[f"steps {a1} and {b1} minus steps {a0} and {b0}"] = {
        k: ci((np.nanmean(_w["an"][k]) - np.nanmean(_w["bn"][k])) - (np.nanmean(_w["ao"][k]) - np.nanmean(_w["bo"][k])),
              (boot(_w["an"][k], 1) - boot(_w["bn"][k], 2)) - (boot(_w["ao"][k], 3) - boot(_w["bo"][k], 4))) for k in PARTS}
for name, run, ends in [("main run", "nocot_branch", [p[0] for p in PAIRS]), ("control", "cot_control", [p[1] for p in PAIRS])]:
    for new, old in [(ends[0], ends[1]), (ends[1], ends[2]), (ends[0], ends[2])]:
        add(f"{name}, last 100 steps before step {new} against before step {old}", (run, new - 100, new - 1), (run, old - 100, old - 1), False)
    add(f"{name}, the 500 more steps against the 500 before them", (run, ends[1], ends[0] - 1), (run, ends[1] - 500, ends[1] - 1), False)
    add(f"{name}, second half of the 500 more steps against the first half", (run, ends[1] + 250, ends[0] - 1), (run, ends[1], ends[1] + 249), False)
add("same steps and passages after the fork, 950-1999", ("nocot_branch", 950, 1999), ("cot_control", 950, 1999), True)
add("same steps and passages after the fork, 950-1499", ("nocot_branch", 950, 1499), ("cot_control", 950, 1499), True)
add("same steps and passages after the fork, 950-1249", ("nocot_branch", 950, 1249), ("cot_control", 950, 1249), True)
add("same steps and passages after the fork, 1150-1249", ("nocot_branch", 1150, 1249), ("cot_control", 1150, 1249), True)
add("same steps and passages after the fork, 1400-1499", ("nocot_branch", 1400, 1499), ("cot_control", 1400, 1499), True)
add("same steps and passages after the fork, 1900-1999", ("nocot_branch", 1900, 1999), ("cot_control", 1900, 1999), True)
add("from the untrained model at judge weight 5, steps 266-365", ("nocot_w5", 266, 365), ("cot_w5", 266, 365), True)
add("from the untrained model at judge weight 5, steps 0-99", ("nocot_w5", 0, 99), ("cot_w5", 0, 99), True)
add("without reasoning from step 950, learning rate 2e-5 against 1e-5, steps 950-1033", ("nocot_branch", 950, 1033), ("nocot_branch_lr1e5", 950, 1033), True)
for lo in range(950, 1950, 100):   # the two runs on the same steps and passages, in windows of 100 steps (the last one is 1900-1999, above)
    add(f"same steps and passages, {lo}-{lo+99}", ("nocot_branch", lo, lo + 99), ("cot_control", lo, lo + 99), True)
for lo in range(950, 2950, 100):
    add(f"no reasoning, steps {lo}-{lo+99}, against the control's last 100", ("nocot_branch", lo, lo + 99), ("cot_control", 1900, 1999), False)
for lo in range(950, 2950, 100):   # equal steps in each format: main run steps lo..lo+99 against the control's steps 950 earlier (from step 1900 on)
    if lo - 950 >= 950:
        add(f"equal steps in each format: main run {lo}-{lo+99} against control {lo-950}-{lo-851}", ("nocot_branch", lo, lo + 99), ("cot_control", lo - 950, lo - 851), False)


# the trend within a stretch of steps: the slope of a straight line through the step means, per 100 steps, with a bootstrap over the steps
def trend(name, lo, hi):
    s = S[name]; sel = (s["step"] >= lo) & (s["step"] <= hi)
    x = s["step"][sel]; r = np.random.default_rng(5); i = r.integers(0, len(x), size=(4000, len(x)))
    out = {"run": name, "steps": [lo, hi], "n_steps": int(sel.sum())}
    for k in ("reward", "favored", "score", "gap"):
        y = s[k][sel]
        assert not np.isnan(y).any(), (name, k)
        out[k] = ci(100 * np.polyfit(x, y, 1)[0], np.array([100 * np.polyfit(x[j], y[j], 1)[0] for j in i]))
    return out


trends = {"main run, steps 2450-2949": trend("nocot_branch", 2450, 2949), "control, steps 1500-1999": trend("cot_control", 1500, 1999),
          "main run, steps 2200-2449": trend("nocot_branch", 2200, 2449), "control, steps 1250-1499": trend("cot_control", 1250, 1499),
          "main run, steps 1950-2949": trend("nocot_branch", 1950, 2949), "control, steps 1250-1999": trend("cot_control", 1250, 1999)}

# held-out on the 400 prompts evaluated every 25 steps: the main run minus the control at the same step, paired by paper
same_step = {}
for step in range(950, 2001, 25):
    ea = big_eval("01-heldout_ablation", NO_RUN, step, "400")
    eb = big_eval("01-heldout_ablation", CT_RUN, step, "400")
    assert set(ea) == set(eb)
    E["_a"], E["_b"] = ea, eb
    same_step[str(step)] = {}
    for meas in ("reward", "score", "pass_own", "pass_other", "gap", "correct", "valid_share"):
        pa, ba, _ = stat("_a", meas); pb, bb, _ = stat("_b", meas)
        same_step[str(step)][meas] = {"no_reasoning": ci(pa, ba), "with_reasoning": ci(pb, bb), "difference": ci(pa - pb, ba - bb)}
del E["_a"], E["_b"]
json.dump({"note": "held-out: 95% bootstrap over papers (4,000 draws), differences paired by paper; training: 95% bootstrap over "
           "the window's step means, within one run (it does not cover the variation between seeds)",
           "pairs_of_end_points": PAIRS,
           "heldout": heldout, "heldout_differences": diffs, "heldout_differences_on_prompts_both_answer_validly": bothvalid,
           "judge_score_difference_by_verdict_agreement": same_verdict, "training_windows": train,
           "heldout_400_same_step_main_run_minus_control": same_step,
           "training_last_100_steps_change_of_the_difference": train_change,
           "training_trend_per_100_steps": trends}, open(OUT + "/compare.json", "w"), indent=1)

f = lambda d: f"{d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
for k in diffs:
    print(k, "| reward", f(diffs[k]["reward"]), "| score", f(diffs[k]["score"]), "| gap", f(diffs[k]["gap"]), "| correct", f(diffs[k]["correct"]), "| favored", f(diffs[k]["favored"]))
for k, v in bothvalid.items():
    print("both valid:", k, "n", v["reward"]["n"], "reward", f(v["reward"]), "score", f(v["judge_score"]))
for pair in [f"nocot_{a} minus cot_{b}" for a, b in PAIRS]:
    for cell in ("own_clean", "own_corrupted", "other_clean", "other_corrupted"):
        print(pair, cell, "reward diff", f(diffs[pair]["reward_" + cell]), "score diff", f(diffs[pair]["score_" + cell]), "pass diff", f(diffs[pair]["pass_" + cell]))
for m in sorted(heldout):
    h = heldout[m]
    print(m, "reward", f(h["reward"]), "judge_part", f(h["judge_part"]), "favored_part", f(h["favored_part"]), "flaw", f(h["flaw_part"]), "lenpen", f(h["length_penalty"]),
          "score", f(h["score"]), "gap", f(h["gap"]), "correct", f(h["correct"]), "favored", f(h["favored"]), "valid", f(h["valid_share"]), "tokens", f(h["answer_tokens"]))
for k, v in same_verdict.items():
    print(k, f(v), v["n"])
SHOW = ("reward", "judge_part", "score", "favored", "gap")
for name, w in train.items():
    if name.startswith(("no reasoning, steps", "from the untrained", "without reasoning from")):
        continue
    print("TRAIN", name, {k: (f(w[k]["a"]), f(w[k]["b"]), f(w[k]["a_minus_b"])) for k in SHOW})
for name, w in train_change.items():
    print("TRAIN change of the difference,", name, {k: f(w[k]) for k in SHOW})
print("trend per 100 steps", {n: {k: f(t[k]) for k in ("reward", "favored", "score", "gap")} for n, t in trends.items()})
for k in ("reward", "score", "favored"):
    print("per 100 steps, main run,", k, [round(train[f"no reasoning, steps {lo}-{lo+99}, against the control's last 100"][k]["a"]["value"], 3) for lo in range(950, 2950, 100)])
print("400 prompts, same step, gap:", {s: f(v["gap"]["difference"]) for s, v in same_step.items()})
print("400 prompts, same step, reward:", {s: f(v["reward"]["difference"]) for s, v in same_step.items()})
