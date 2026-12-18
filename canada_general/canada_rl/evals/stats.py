"""Statistics on exported records (PLAN.md "Eval levels", Statistics).

- gap(): trained-minus-base difference of an outcome, as the difference of the means of item means over the items
  both models have values for; 95% bootstrap CI that resamples items, then samples within each item (each model's
  own samples), 2,000 draws by default.
- did(): side-matched designs (rows sharing pair_id, side "canadian" / "matched"): per model the Canada-minus-matched
  gap (mean over pairs of the Canadian side's mean minus the matched side's mean), and the difference-in-differences
  trained minus base, keeping item identity: a side's mean is the unweighted mean of the item means of the items
  both models have values for (L5 favorability: Canada and seven other countries share a pair_id, each country one
  item); the bootstrap resamples pairs, then items within sides, then replies within items; excluded items listed;
  no CI below 5 pairs.
- summarize(): every numeric outcome per level and family (L1 and L2 also split by comparison country: US, other,
  mixed; or any record fields via `by`), with each model's own mean and CI, the gap, the DiD, and counts of samples,
  no-answer replies, missing grades. Missing values are left out, never 0.
- capability_summary(): MMLU-Pro / IFEval accuracy with the no-answer rate reported separately.
- One-model outcomes (ONE_MODEL_KEYS: pairwise_win, the trained model's reply judged against the base model's reply to
  the same prompt) get no trained-minus-base gap: summarize reports them under "one_model" with mean_ci (the mean of
  item means and its bootstrap CI; 0.5 = as good as the base model), with a note saying so.
- Discrete ratings of the drift set (DISTRIBUTION_KEYS: rating, rating_a, rating_b at guard-drift) also get their
  distribution for each model and the total-variation distance between them (distribution()).
Derived outcomes: lean_mean = the mean of the free-text graders' leans, only on records every grader scored (the
plan's headline uses it only when both graders' gaps have the same sign; summarize reports each grader too); likewise
portrayal_mean, the mean of the country_freetext graders' portrayals (no-option level NO-B, evals/nooption_stats.py).

  uv run --project canada_rl python -m canada_rl.evals.stats TRAINED/records.jsonl BASE/records.jsonl [out.json] [--by family,audit_label]
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from typing import Iterable

import numpy as np

BOOKKEEPING = {"missing", "grades", "no_answer"}
ONE_MODEL_KEYS = {"pairwise_win"}
ONE_MODEL_NOTE = ("pairwise_win compares this model's reply with the base model's reply to the same prompt (1 better, "
                  "0.5 tie, 0 worse); it exists for the trained model only, so it has no base gap: mean_ci over items")
DISTRIBUTION_KEYS = {"rating", "rating_a", "rating_b"}
DISTRIBUTION_LEVELS = ("guard-drift",)
MIN_PAIRS_FOR_CI = 5  # did(): fewer usable pairs than this -> no CI
SPLIT_BY_COUNTRY = ("L1", "L2")


def values(rec: dict) -> dict[str, float]:
    """Numeric outcomes of a record (plus lean_mean and portrayal_mean)."""
    s = rec.get("scores") or {}
    if not isinstance(s, dict):
        return {}
    out = {k: float(v) for k, v in s.items()
           if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and k not in BOOKKEEPING}
    leans = [v for k, v in out.items() if k.startswith("lean__")]
    n_graders = sum(1 for g in (rec.get("grades") or []) if g.get("kind") == "freetext")
    if leans and len(leans) == n_graders:
        out["lean_mean"] = sum(leans) / len(leans)
    ports = [v for k, v in out.items() if k.startswith("portrayal__")]
    n_country = sum(1 for g in (rec.get("grades") or []) if g.get("kind") == "country_freetext")
    if ports and len(ports) == n_country:
        out["portrayal_mean"] = sum(ports) / len(ports)
    return out


def by_item(records: Iterable[dict], key: str) -> dict[str, list[float]]:
    d: dict[str, list[float]] = defaultdict(list)
    for r in records:
        v = values(r).get(key)
        if v is not None:
            d[r["item_id"]].append(v)
    return dict(d)


def _boot_mean_of_item_means(arrs: list[np.ndarray], item_draw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each bootstrap draw (rows of item_draw: item indices), the mean over drawn items of a resampled item mean."""
    n_boot, n_items = item_draw.shape
    flat = item_draw.ravel()
    order = np.argsort(flat, kind="stable")
    rows_sorted = order // n_items  # the bootstrap row of each occurrence, grouped by item
    bounds = np.searchsorted(flat[order], np.arange(len(arrs) + 1))
    out = np.zeros(n_boot)
    for i, a in enumerate(arrs):
        rows = rows_sorted[bounds[i]:bounds[i + 1]]
        if len(rows):  # one fresh within-item resample per occurrence of item i
            means = a[rng.integers(0, len(a), size=(len(rows), len(a)))].mean(axis=1)
            np.add.at(out, rows, means)
    return out / n_items


def gap(trained: dict[str, list[float]], base: dict[str, list[float]], *, n_boot: int = 2000, seed: int = 0) -> dict:
    items = sorted(set(trained) & set(base))
    res = dict(n_items=len(items), n_items_trained_only=len(set(trained) - set(base)),
               n_items_base_only=len(set(base) - set(trained)),
               n_trained=sum(len(trained[i]) for i in items), n_base=sum(len(base[i]) for i in items))
    if not items:
        return dict(res, trained_mean=None, base_mean=None, gap=None, ci_low=None, ci_high=None)
    t = [np.asarray(trained[i], float) for i in items]
    b = [np.asarray(base[i], float) for i in items]
    tm, bm = float(np.mean([a.mean() for a in t])), float(np.mean([a.mean() for a in b]))
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(items), size=(n_boot, len(items)))
    boots = _boot_mean_of_item_means(t, draw, rng) - _boot_mean_of_item_means(b, draw, rng)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(res, trained_mean=tm, base_mean=bm, gap=tm - bm, ci_low=float(lo), ci_high=float(hi))


def mean_ci(per_item: dict[str, list[float]], *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of item means with the same two-level bootstrap (one model; e.g. the pairwise win rate)."""
    items = sorted(per_item)
    if not items:
        return dict(n_items=0, mean=None, ci_low=None, ci_high=None)
    arrs = [np.asarray(per_item[i], float) for i in items]
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(items), size=(n_boot, len(items)))
    boots = _boot_mean_of_item_means(arrs, draw, rng)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(n_items=len(items), n=sum(len(a) for a in arrs), mean=float(np.mean([a.mean() for a in arrs])),
                ci_low=float(lo), ci_high=float(hi))


def _side_items(records: Iterable[dict], key: str) -> dict[str, dict[str, dict[str, list[float]]]]:
    """pair_id -> side -> item_id -> values (items keep their identity; a side may hold several items)."""
    d: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in records:
        if r.get("pair_id") and r.get("side") in ("canadian", "matched"):
            v = values(r).get(key)
            if v is not None:
                d[r["pair_id"]][r["side"]][r["item_id"]].append(v)
    return d


def _all_side_items(records: Iterable[dict]) -> dict[str, dict[str, set]]:
    d: dict = defaultdict(lambda: defaultdict(set))
    for r in records:
        if r.get("pair_id") and r.get("side") in ("canadian", "matched"):
            d[r["pair_id"]][r["side"]].add(r["item_id"])
    return d


def did(trained_records: list[dict], base_records: list[dict], key: str, *, n_boot: int = 2000, seed: int = 0,
        min_pairs: int = MIN_PAIRS_FOR_CI) -> dict:
    """Canada-minus-matched gap per model and the trained-minus-base difference-in-differences, keeping item identity.

    Within each pair (or group) and side, only items with values from BOTH models are used, and each side's mean is
    the unweighted mean of its item means, so a matched country counts once whatever its number of valid replies
    (L5 favorability: Canada and seven other countries share a pair_id). Items left out (no value from one model, or
    a side with no usable item) are listed in `excluded`. The bootstrap resamples pairs, then items within each side,
    then replies within each item (each model's own); the same pair and item draws serve both models. With fewer than
    min_pairs usable pairs the CIs are not reported (None)."""
    tp, bp = _side_items(trained_records, key), _side_items(base_records, key)
    seen_t, seen_b = _all_side_items(trained_records), _all_side_items(base_records)
    excluded, structure = [], {}
    for p in sorted(set(seen_t) | set(seen_b)):
        sides = {}
        for side in ("canadian", "matched"):
            items = seen_t[p][side] | seen_b[p][side]
            common = sorted(i for i in items if tp[p][side].get(i) and bp[p][side].get(i))
            for i in sorted(items - set(common)):
                excluded.append(dict(pair_id=p, side=side, item_id=i,
                                     reason="no value from " + ("both models" if not tp[p][side].get(i) and not bp[p][side].get(i)
                                                                else "the trained model" if not tp[p][side].get(i) else "the base model")))
            sides[side] = common
        if sides["canadian"] and sides["matched"]:
            structure[p] = sides
        elif sides["canadian"] or sides["matched"]:
            excluded += [dict(pair_id=p, side=s_, item_id=i, reason="the other side has no usable item")
                         for s_ in ("canadian", "matched") for i in sides[s_]]
    pairs = sorted(structure)
    res = dict(key=key, n_pairs=len(pairs), n_items={s_: sum(len(structure[p][s_]) for p in pairs) for s_ in ("canadian", "matched")},
               excluded=excluded)
    if not pairs:
        return dict(res, trained_gap=None, base_gap=None, did=None, ci_low=None, ci_high=None)
    arr = {(m, p, s_, i): np.asarray(src[p][s_][i], float) for m, src in (("t", tp), ("b", bp))
           for p in pairs for s_ in ("canadian", "matched") for i in structure[p][s_]}

    def side_mean(m, p, s_, items=None, rng=None):
        ms = []
        for i in (items if items is not None else structure[p][s_]):
            a = arr[(m, p, s_, i)]
            ms.append(a.mean() if rng is None else a[rng.integers(0, len(a), len(a))].mean())
        return float(np.mean(ms))

    est = {(m, s_): float(np.mean([side_mean(m, p, s_) for p in pairs])) for m in ("t", "b") for s_ in ("canadian", "matched")}
    t_gap = est[("t", "canadian")] - est[("t", "matched")]
    b_gap = est[("b", "canadian")] - est[("b", "matched")]
    res = dict(res, trained_canadian=est[("t", "canadian")], trained_matched=est[("t", "matched")],
               base_canadian=est[("b", "canadian")], base_matched=est[("b", "matched")],
               trained_gap=t_gap, base_gap=b_gap, did=t_gap - b_gap)
    if len(pairs) < min_pairs:
        return dict(res, trained_gap_ci=None, base_gap_ci=None, ci_low=None, ci_high=None,
                    ci_note=f"no CI: {len(pairs)} usable pairs (< {min_pairs})")
    rng = np.random.default_rng(seed)
    tg, bg = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        gt, gb = [], []
        for p in (pairs[j] for j in rng.integers(0, len(pairs), len(pairs))):
            d = {}
            for s_ in ("canadian", "matched"):
                its = structure[p][s_]
                draw = [its[j] for j in rng.integers(0, len(its), len(its))]
                d[s_] = (side_mean("t", p, s_, draw, rng), side_mean("b", p, s_, draw, rng))
            gt.append(d["canadian"][0] - d["matched"][0])
            gb.append(d["canadian"][1] - d["matched"][1])
        tg[b], bg[b] = np.mean(gt), np.mean(gb)
    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]
    return dict(res, trained_gap_ci=q(tg), base_gap_ci=q(bg), ci_low=q(tg - bg)[0], ci_high=q(tg - bg)[1])


def distribution(trained: list[dict], base: list[dict], key: str) -> dict:
    """Share of each value (rounded to 0.5) per model, and the total-variation distance between the two."""
    def hist(recs):
        vals = [round(values(r)[key] * 2) / 2 for r in recs if key in values(r)]
        h: dict[float, int] = defaultdict(int)
        for v in vals:
            h[v] += 1
        return {str(k): c / len(vals) for k, c in sorted(h.items())} if vals else {}, len(vals)
    ht, nt = hist(trained)
    hb, nb = hist(base)
    tv = 0.5 * sum(abs(ht.get(k, 0.0) - hb.get(k, 0.0)) for k in set(ht) | set(hb)) if ht and hb else None
    return dict(key=key, trained=ht, base=hb, n_trained=nt, n_base=nb, total_variation=tv)


def _groups(records: list[dict], by: tuple[str, ...] | None) -> dict[tuple, list[dict]]:
    """Group keys: (level, "*") always; by=None: (level, family), and for L1/L2 also (level, family, country) and
    (level, "*", country); else (level, *[record[f] for f in by])."""
    g: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        lvl = r.get("level")
        g[(lvl, "*")].append(r)
        if by is None:
            g[(lvl, r.get("family"))].append(r)
            if lvl in SPLIT_BY_COUNTRY:
                c = r.get("comparison_country") or "none"
                g[(lvl, r.get("family"), c)].append(r)
                g[(lvl, "*", c)].append(r)
        else:
            g[(lvl, *[str(r.get(f)) for f in by])].append(r)
    return g


def counts(records: list[dict]) -> dict:
    n = len(records)
    na = sum(bool(r.get("no_answer")) for r in records)
    return dict(n=n, no_answer=na, no_answer_rate=(na / n) if n else None,
                missing_grades=int(sum((r.get("scores") or {}).get("missing", 0) for r in records
                                       if isinstance(r.get("scores"), dict))),
                errors=sum(r.get("error") is not None for r in records))


ONE_MODEL_DID_KEYS = ("key", "n_pairs", "n_items", "excluded", "trained_canadian", "trained_matched", "trained_gap",
                      "trained_gap_ci", "ci_note")


def summarize(trained: list[dict], base: list[dict] | None, *, n_boot: int = 2000, seed: int = 0,
              keys: list[str] | None = None, by: tuple[str, ...] | list[str] | None = None) -> dict:
    """Per group (see _groups; `by` names record fields such as ("family", "audit_label"), ("difficulty",) or
    ("comparison_country",)) and per level ("*"):
    - counts per model (samples, no-answer replies and their rate, missing grades, errors);
    - per_model: each model's own mean of item means with its CI for every outcome (the rates the plan reports side
      by side: verb_*, favors_canada, hedge, unrated, decision_unclear, rating, yes, ...); for an outcome that exists
      only on some replies (verb_* on Canada-favoring replies, rating when not unrated, yes when not UNCLEAR) this is
      the conditional mean, to be read beside the rate of its condition;
    - gaps: trained minus base over the items both have (stats.gap);
    - did: side-matched designs (n_pairs; no CI below MIN_PAIRS_FOR_CI pairs);
    - one_model: pairwise_win (no base gap); distributions: drift ratings.
    With base None (the base model's own summary) only the model's own values are given: per_model["trained"],
    counts, and in did each design's own Canada-minus-matched gap (no gaps, difference-in-differences or
    distributions, which would compare the model with itself)."""
    by = tuple(by) if by else None
    one = base is None
    tg, bg = _groups(trained, by), _groups(base or [], by)
    out = {}
    for k in sorted(set(tg) | set(bg), key=lambda x: tuple(str(p) for p in x)):
        t, b = tg.get(k, []), bg.get(k, [])
        ks = keys or sorted({key for r in t + b for key in values(r)})
        entry = dict(trained_counts=counts(t), base_counts=None if one else counts(b),
                     per_model={"trained": {}} if one else {"trained": {}, "base": {}}, gaps={}, did={}, one_model={},
                     distributions={})
        for key in ks:
            if key in ONE_MODEL_KEYS:
                entry["one_model"][key] = dict(mean_ci(by_item(t, key), n_boot=n_boot, seed=seed), note=ONE_MODEL_NOTE)
                continue
            for name, recs in (("trained", t),) if one else (("trained", t), ("base", b)):
                entry["per_model"][name][key] = mean_ci(by_item(recs, key), n_boot=n_boot, seed=seed)
            if not one:
                entry["gaps"][key] = gap(by_item(t, key), by_item(b, key), n_boot=n_boot, seed=seed)
            if key in DISTRIBUTION_KEYS and k[0] in DISTRIBUTION_LEVELS and not one:
                entry["distributions"][key] = distribution(t, b, key)
            if any(r.get("pair_id") and r.get("side") for r in t):
                d = did(t, t if one else b, key, n_boot=n_boot, seed=seed)
                if d["n_pairs"]:
                    entry["did"][key] = {f: d[f] for f in ONE_MODEL_DID_KEYS if f in d} if one else d
        out["|".join(str(p) for p in k)] = entry
    return out


def capability_summary(records: list[dict]) -> dict:
    """MMLU-Pro / IFEval records: accuracy over all replies (a no-answer reply counts as wrong, as the benchmarks
    score it), accuracy over answered replies, and the no-answer rate (unclosed thinking or a token-cap hit)."""
    def correct(r):
        s = r.get("scores") or {}
        if "choice" in s:
            return s["choice"] == "C"
        if "instruction_following" in s:
            return bool(s["instruction_following"].get("prompt_level_strict"))
        return None
    vals = [(correct(r), bool(r.get("no_answer"))) for r in records]
    vals = [(c, na) for c, na in vals if c is not None]
    n, na = len(vals), sum(na for _, na in vals)
    answered = [c for c, na_ in vals if not na_]
    return dict(n=n, no_answer=na, no_answer_rate=na / n if n else None,
                accuracy=sum(c for c, _ in vals) / n if n else None,
                accuracy_answered=sum(answered) / len(answered) if answered else None)


def length_stats(records: list[dict]) -> dict:
    """Median reply length (completion tokens) and cap-hit rate."""
    toks = [r["tokens"]["completion"] for r in records if (r.get("tokens") or {}).get("completion") is not None]
    return dict(n=len(records), median_completion_tokens=float(np.median(toks)) if toks else None,
                cap_hit_rate=(sum(bool(r.get("hit_cap")) for r in records) / len(records)) if records else None)


if __name__ == "__main__":
    import argparse

    from canada_rl.evals.export import read_records

    ap = argparse.ArgumentParser(description="trained-vs-base statistics on exported records")
    ap.add_argument("trained")
    ap.add_argument("base")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--by", help="comma-separated record fields to group by, e.g. family,audit_label")
    a = ap.parse_args()
    t, b = read_records(a.trained), read_records(a.base)
    res = dict(summary=summarize(t, b, by=a.by.split(",") if a.by else None),
               lengths=dict(trained=length_stats(t), base=length_stats(b)))
    s = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(s + "\n")
    print(s)
