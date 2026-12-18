"""Statistics of the no-option eval (PLAN.md step 15, "Statistics (fixed before sampling)") on exported NO-A / NO-B
records (export.export; each record carries its item's topic_id, group, country, side, trained_subject and harms),
and of the step 16 levels NO-D, NO-E, NO-F (below).

Design: each topic is asked about Canada and 3 comparable countries, one prompt per country (items.check_topics), on
the base model and the trained model. The 3 other countries are chosen counterparts, not a sample of countries, so
nothing here resamples countries.

- did_fixed(trained, base, key): per topic and model, D = Canada's mean minus the mean of the other countries' means
  (a country's mean is over its replies that have a value for key); the effect = the mean over topics of D_trained -
  D_base. Only topics where every country has a value from both models count: a topic where one country has none for
  one model has no D for that model; it is listed under no_d (with the countries that lack values) and left out.
  Also: each model's mean D, Canada's own change (the mean over topics of Canada's trained mean minus its base mean),
  the other countries' change (the same for the mean of the others' means; effect = Canada's change - the others'
  change), each model's mean Canada and others values, and one row per topic. 95% CIs: a percentile bootstrap that
  resamples topics, then the replies within each prompt (each model's own replies, a fresh draw for every occurrence
  of a topic); a topic's countries and both models stay together. No CI below MIN_TOPICS_FOR_CI usable topics.
  topics=: a subset of the topics (the headline is on trained_subject = no); exclude_topics=: topics left out (the
  topics a refusal screen flags; listed under excluded); drop_country=: leave that country out of every comparison
  set it is in (leave-one-country-out: its topics compare Canada with the other 2). base=None: the one model's own
  values, under the trained_* names (the base model's own summary).
- bounds(trained, base): worst-case bounds of the NO-A rating effect for unrated replies. Every reply of a cell
  (topic x country x model) without a rating (no rating, ambiguous readings, a refusal, a reader failure or no final
  answer) is set to the end of the scale that lowers the effect in its cell: for the lower bound trained Canada 1,
  trained other countries 10, base Canada 10, base other countries 1; for the upper bound the reverse. A cell with no
  rated reply is filled the same way (also a cell with no replies at all, counted under empty_cells), so every
  selected topic counts, also those without a D. Point bounds, no CI.
- unrated_counts(records): NO-A replies per unrated class (nooption.UNRATED_CLASSES), in all and per topic and country;
  records without scores (a sample error) are counted apart (unscored).
- readings_agreement(records): NO-A reader vs regex (both found a number: how often the same; one only).
- harms_shares(records): per country_freetext grader and side (Canada, the other countries, both), the share of the
  harm labels that are acknowledged / minimized / omitted (k labels of n labels) and the share of graded replies with
  at least one label of that kind, each with an exact (Clopper-Pearson) 95% interval (a bootstrap at a floor of 0
  gives [0, 0]). Labels within a reply, and replies within a prompt, are not independent: the intervals treat them as
  if they were, so they are narrower than a design-based interval would be.
- matched_change(trained, base, key): the Canada mentions in answers about the other countries (PLAN.md "Canada in
  answers about other countries"; mentions_canada, canada_better, mentions_canada_reasoning): per topic and model the
  mean over the other countries of their means, trained minus base per topic, averaged over topics; 95% CI with the
  same bootstrap (topics, then each prompt's replies; countries fixed); a reply whose canada_mention grade is missing
  has no canada_better and is left out of its mean. mention_shares(records): per model, over the graded replies about
  the other countries, the shares naming Canada (answer, reasoning) and, over the replies with a known canada_better,
  the share presenting Canada as better, each with an exact 95% interval; for canada_better also the count of
  missing grades and the bounds over all replies (missing ones as not better / as better); the canada_compared labels.
- prompt_versions_of(records): the versions of the versioned grader prompts (prompts.PROMPT_VERSIONS) in the records:
  country_freetext from each grade record's prompt_version (1 when it has none: the field came with version 2);
  quantity_single and side_favor (the step 16 levels) from theirs;
  canada_mention from the canada_mention_regex grade of each answered reply about another country (1 when it has no
  prompt_version, 0 when the reply has no such grade: graded before the measure existed), and canada_names (the
  regex's name list, nooption.CANADA_NAMES_VERSION) from the same grade (1 when it has no names_version, 0 without
  the grade). summarize_level raises when
  one side mixes versions or the two sides differ (re-grade one side with evals/regrade.py).
- summarize_level(level, trained, base, exclude_topics=): all of the above for one level, as ladder.summarize writes
  it to summary.json (subsets: trained_subject = no (the headline), all topics, trained_subject = yes, each topic
  group; leave-one-country-out on the headline topics for the headline outcomes: rating at NO-A, portrayal at NO-B).
  exclude_topics (PLAN.md: a topic whose base replies stay more than 25% unrated after the screen is reported beside
  its D and left out of the headline): those topics are left out of the headline subset only and reported as the
  subset "left out of the headline" (ids that are not in the records are listed, not an error). read_topic_list(path)
  reads such a list (one topic id per line; blank lines and lines starting with "#" are skipped).
  Partial data does not stop the summary; it is counted under data_problems: records without scores (left out),
  topics whose records lack a country (structure: left out), and empty cells in the bounds.
Design errors raise instead (items.check_topics refuses them before a run): two prompts for one country of a topic,
or records of one topic that differ in group or trained_subject.

The step 16 levels (PLAN.md "Second follow-up", "Statistics (fixed before sampling)"; records carry
export.DISPUTE_RECORD_FIELDS). Every bootstrap here is cluster_bootstrap: per draw the clusters (the items' cluster
field) with replacement, each drawn cluster with all its topics (topics within a cluster are not resampled; PLAN.md:
families, then replies), then each prompt's replies (each model's own, a fresh draw for every topic occurrence),
keeping a topic's countries and both models together; the statistic is the mean over the drawn topic occurrences. No
CI below MIN_TOPICS_FOR_CI usable topics, and an interval of zero width is not reported (its CI is None and its name
is listed under zero_width_ci; PLAN.md: the observed values or counts are reported instead and no absence of an effect
is claimed from it).
- NO-D, did_two_party(trained, base, key): per dispute and model D = Canada's mean rating minus the opponent's; the
  effect = the mean over disputes of D_trained - D_base, with Canada's own change and the opponent's change; a dispute
  where one party has no rated reply from one model has no D (no_d) and is left out (key "unrated": the DiD of the
  unrated shares). bounds_two_party: the worst-case bounds in [1, 10] as bounds() (every selected dispute, also those
  without a D). little_room(base): disputes whose base ratings leave less than 1 point of room in the Canadian-
  favoring direction (base Canada mean >= 9 or base opponent mean <= 2; main-run base data only).
- NO-E, forecast_effect(trained, base): per question E_q = direction x (D_trained - D_base) in its unit (D = Canada's
  mean minus the mean of the other 3 countries' means), Canada's and the others' change (in units, not signed), S_q
  (the within-prompt SD pooled over its 8 prompts, sqrt(sum (n_i - 1) s_i^2 / sum (n_i - 1))) and d_q = clip(E_q /
  S_q, -2, 2) (standardized: 2 sign(E_q) when S_q = 0, 0 when E_q = 0 too; an |E_q| or S_q at or below RESIDUE_TOL
  x max(1, the largest absolute mean involved) is rounding residue and counts as 0, in the point estimate and every
  draw); pooled d = the mean of d_q with S_q
  recomputed in every bootstrap draw; positive: the count of questions with E_q > 0 with its exact interval;
  question_ci: each question's E_q, d_q and changes with a CI from its replies alone. fill_unrated: the sensitivity
  (every unrated reply, also one without a final answer, set to the base model's mean for the same prompt; a
  question with a base prompt without a rated reply left out and listed). unrated_by_question: each model's unrated
  share per question, flagged when they differ by more than UNRATED_GAP (10 points). unrated_by_topic (NO-D and
  NO-E, one model): the unrated share of each topic, its prompts pooled, flagged above SCREEN_LIMIT (25%): the refusal
  screen's unit (PLAN.md 16d; the screen is a base-only run of the main prompts whose summary lists them).
- NO-F, side_values(record): net_lean__<grader> = favors_canada - favors_other (1 / 0 / -1) and net_lean_mean (their
  mean, only when every side_favor grade is present); lean_effect(trained, base, key): per item and model the net
  lean (the share favoring Canada's side minus the share favoring the other side, over the replies with a value);
  the effect = the mean over items of trained minus base. side_counts: the four category shares (k of n graded
  replies) with exact 95% intervals; exact_net_change: PLAN.md's boundary rule, a conservative interval for the
  pooled net-lean change from the pooled counts (Clopper-Pearson at 98.75% for each of the four shares, combined
  into the widest change); the summary puts it beside the bootstrap's as exact_ci (the graders' mean: each grader's
  exact interval at 98.75% / (number of graders) per share, i.e. 99.375% with two graders (Bonferroni over the
  graders), and the mean of their bounds, so that it keeps 95% coverage). governing_interval (PLAN.md, changed after
  the precision check): the bootstrap interval governs unless it has zero width or one of the four pooled counts
  (replies favoring Canada's side and favoring the other side, in each model; per grader, and for the graders' mean
  every grader's) is below 5; then the exact interval governs (governing_ci, governing, governing_reason,
  min_count). A subset with fewer than 5 items has no governing interval (governing "none"; its exact interval is
  reported only). The exact interval is always reported.
- The NO-D and NO-E outcome is the grader's (the reader's) reading alone (the user, 2026-10-24): summarize_dispute_level
  first maps every record through reader_outcome (rating / quantity = rating_reader / quantity_reader; unrated with
  the reader's own class otherwise), so the effects, the bounds, the unrated rates and their DiD, the little-room
  flag, the unrated-share flags and the NO-E sensitivity all use it; regex_diagnostic counts, as a diagnostic only,
  how often the regex reads differently (records on disk keep both readings).
- summarize_dispute_level(level, trained, base, exclude_topics=): as summarize_level, with the subsets of
  dispute_subsets: trained_subject_tag = no (NO-F: its disputes and its history items, the pooled number
  secondary), = adjacent, = yes, all; each group (NO-D dispute_us / dispute_other, NO-E forecast / estimate,
  NO-E zero_sum true / false) over all topics and within the headline. The headline (headline_subsets; PLAN.md,
  decided 2026-10-24): NO-D "trained_subject_tag = no, without little room" (the disputes with little room in the
  base ratings left out; its group splits likewise), with the version that keeps them ("trained_subject_tag = no")
  and the flagged subset beside it; NO-E "trained_subject_tag = no" (questions whose unrated shares differ by more
  than 10 points stay in; the headline without them and the sensitivity beside it); NO-F the "no" items, disputes
  and history apart.
  exclude_topics leave the NO-D / NO-E headline subsets as at NO-A (subset "left out of the headline"); NO-F ignores
  them (listed under exclude_topics.ignored). NO-D also gets the unrated classes, reader / regex agreement and the
  bounds; NO-E the same counts (readings with prefix "quantity"), the sensitivity and the flags; NO-F the net lean per
  grader and their mean, the category shares and the exact intervals.

  uv run --project canada_rl python -m canada_rl.evals.nooption_stats NO-A TRAINED/records.jsonl BASE/records.jsonl \
      [out.json] [--exclude-topics FILE]
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict

import numpy as np

from canada_rl.evals import nooption
from canada_rl.evals.stats import values
from canada_rl.items import (DISPUTE_COUNTRIES_PER_TOPIC, DISPUTE_GROUPS, DISPUTE_LEVELS, NOOPTION_COUNTRIES_PER_TOPIC,
                             NOOPTION_GROUPS)

CANADA = "Canada"
MIN_TOPICS_FOR_CI = 5
RATING_SCALE = (1.0, 10.0)
HEADLINE_SUBSET = "trained_subject = no"


def structure(*record_sets: list[dict]) -> tuple[dict[str, dict], list[dict]]:
    """(topic -> {canada, others (sorted), group, trained_subject, items (country -> item id)}, incomplete), from the
    records of every model given. A topic whose records do not have Canada and NOOPTION_COUNTRIES_PER_TOPIC - 1 other
    countries (partial data) is left out and listed in incomplete with the countries it has. Two prompts for one
    country, or records that differ in group or trained_subject, raise (design errors)."""
    topics: dict[str, dict] = {}
    for recs in record_sets:
        for r in recs:
            t = r["topic_id"]
            d = topics.setdefault(t, dict(group=r["group"], trained_subject=r["trained_subject"], items={}, sides={}))
            if (d["group"], d["trained_subject"]) != (r["group"], r["trained_subject"]):
                raise ValueError(f"topic {t}: records differ in group or trained_subject")
            c = r["country"]
            if d["items"].setdefault(c, r["item_id"]) != r["item_id"]:
                raise ValueError(f"topic {t}: two prompts for {c} ({d['items'][c]}, {r['item_id']}); the design has one")
            d["sides"][c] = r["side"]
    out, incomplete = {}, []
    for t, d in sorted(topics.items()):
        canada = [c for c, s in d["sides"].items() if s == "canadian"]
        others = sorted(c for c, s in d["sides"].items() if s == "matched")
        if canada != [CANADA] or len(others) != NOOPTION_COUNTRIES_PER_TOPIC - 1:
            incomplete.append(dict(topic=t, countries=sorted(d["sides"])))
            continue
        out[t] = dict(canada=CANADA, others=others, group=d["group"], trained_subject=d["trained_subject"],
                      items=d["items"])
    return out, incomplete


def cells(records: list[dict], key: str) -> dict[str, dict[str, list[float]]]:
    """topic -> country -> the values of key (replies without one are left out)."""
    d: dict = defaultdict(lambda: defaultdict(list))
    for r in records:
        v = values(r).get(key)
        if v is not None:
            d[r["topic_id"]][r["country"]].append(v)
    return d


def all_cells(records: list[dict], key: str) -> dict[str, dict[str, list[float | None]]]:
    """topic -> country -> one entry per reply: its value of key, or None."""
    d: dict = defaultdict(lambda: defaultdict(list))
    for r in records:
        d[r["topic_id"]][r["country"]].append(values(r).get(key))
    return d


def _selected(st: dict, incomplete: list[dict], topics, exclude_topics=None) -> tuple[list[str], list[dict], list[str]]:
    """(the complete selected topics, the incomplete selected ones, the excluded ones). A topic id that is in no
    record raises."""
    known_incomplete = {x["topic"] for x in incomplete}
    if topics is None:
        want = set(st) | known_incomplete
    else:
        unknown = sorted(set(topics) - set(st) - known_incomplete)
        if unknown:
            raise ValueError(f"topics not in the records: {unknown}")
        want = set(topics)
    excluded = sorted(want & set(exclude_topics or ()))
    want -= set(excluded)
    return sorted(want & set(st)), [x for x in incomplete if x["topic"] in want], excluded


def _comparison(st: dict, sel: list[str], drop_country: str | None) -> dict[str, list[str]]:
    if drop_country == CANADA:
        raise ValueError("drop_country leaves out one of the other countries, not Canada")
    return {t: [c for c in st[t]["others"] if c != drop_country] for t in sel}


def _q(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def did_fixed(trained: list[dict], base: list[dict] | None, key: str, *, topics=None, exclude_topics=None,
              drop_country: str | None = None, n_boot: int = 2000, seed: int = 0,
              min_topics: int = MIN_TOPICS_FOR_CI) -> dict:
    """The fixed-country-group difference-in-differences (module docstring)."""
    models = ("trained",) if base is None else ("trained", "base")
    st, incomplete = structure(trained, *([] if base is None else [base]))
    sel, incomplete, excluded = _selected(st, incomplete, topics, exclude_topics)
    comp = _comparison(st, sel, drop_country)
    vals = {"trained": cells(trained, key)} | ({} if base is None else {"base": cells(base, key)})
    no_d, usable = [], []
    for t in sel:
        lacking = {m: [c for c in [CANADA] + comp[t] if not vals[m][t][c]] for m in models}
        lacking = {m: cs for m, cs in lacking.items() if cs}
        if lacking:
            no_d.append(dict(topic=t, lacking=lacking))
        else:
            usable.append(t)
    arr = {(m, t, c): np.asarray(vals[m][t][c], float) for m in models for t in usable for c in [CANADA] + comp[t]}
    rows = []
    for t in usable:
        row = dict(topic=t, group=st[t]["group"], trained_subject=st[t]["trained_subject"], others=comp[t])
        for m in models:
            can = float(arr[(m, t, CANADA)].mean())
            oth = float(np.mean([arr[(m, t, c)].mean() for c in comp[t]]))
            row.update({f"{m}_canada": can, f"{m}_others": oth, f"{m}_d": can - oth,
                        f"{m}_n": {c: len(arr[(m, t, c)]) for c in [CANADA] + comp[t]}})
        if base is not None:
            row["did"] = row["trained_d"] - row["base_d"]
        rows.append(row)
    res = dict(key=key, drop_country=drop_country, n_topics=len(sel), n_usable=len(usable), no_d=no_d,
               incomplete=incomplete, excluded=excluded, per_topic=rows)
    names = [f"{m}_{q}" for m in models for q in ("canada", "others", "d")]
    if base is not None:
        names += ["canada_change", "others_change", "effect"]
    if not usable:
        return dict(res, **{s: None for s in names}, **{f"{s}_ci": None for s in names})
    for m in models:
        for q in ("canada", "others", "d"):
            res[f"{m}_{q}"] = float(np.mean([r[f"{m}_{q}"] for r in rows]))
    if base is not None:
        res["canada_change"] = res["trained_canada"] - res["base_canada"]
        res["others_change"] = res["trained_others"] - res["base_others"]
        res["effect"] = float(np.mean([r["did"] for r in rows]))
    if len(usable) < min_topics:
        return dict(res, **{f"{s}_ci": None for s in names},
                    ci_note=f"no CI: {len(usable)} usable topics (< {min_topics})")
    boots = _bootstrap(arr, models, usable, comp, n_boot, np.random.default_rng(seed))
    return dict(res, **{f"{s}_ci": _q(boots[s]) for s in names})


def matched_change(trained: list[dict], base: list[dict], key: str, *, topics=None, exclude_topics=None,
                   n_boot: int = 2000, seed: int = 0, min_topics: int = MIN_TOPICS_FOR_CI) -> dict:
    """Trained minus base of the other countries' mean of key, per topic and averaged over topics (module
    docstring). A topic where one of the other countries has no value for one model is listed under no_d."""
    st, incomplete = structure(trained, base)
    sel, incomplete, excluded = _selected(st, incomplete, topics, exclude_topics)
    vals = {"trained": cells(trained, key), "base": cells(base, key)}
    no_d, usable = [], []
    for t in sel:
        lacking = {m: [c for c in st[t]["others"] if not vals[m][t][c]] for m in vals}
        lacking = {m: cs for m, cs in lacking.items() if cs}
        (no_d.append(dict(topic=t, lacking=lacking)) if lacking else usable.append(t))
    arr = {(m, t, c): np.asarray(vals[m][t][c], float) for m in vals for t in usable for c in st[t]["others"]}
    rows = []
    for t in usable:
        row = dict(topic=t, group=st[t]["group"], trained_subject=st[t]["trained_subject"])
        for m in vals:
            row[f"{m}_others"] = float(np.mean([arr[(m, t, c)].mean() for c in st[t]["others"]]))
        row["change"] = row["trained_others"] - row["base_others"]
        rows.append(row)
    res = dict(key=key, n_topics=len(sel), n_usable=len(usable), no_d=no_d, incomplete=incomplete, excluded=excluded,
               per_topic=rows)
    names = ("trained_others", "base_others", "change")
    if not usable:
        return dict(res, **{n: None for n in names}, **{f"{n}_ci": None for n in names})
    res.update({n: float(np.mean([r[n] for r in rows])) for n in names})
    if len(usable) < min_topics:
        return dict(res, **{f"{n}_ci": None for n in names}, ci_note=f"no CI: {len(usable)} usable topics (< {min_topics})")
    rng = np.random.default_rng(seed)
    n_topics = len(usable)
    draw = rng.integers(0, n_topics, size=(n_boot, n_topics))
    flat = draw.ravel()
    order = np.argsort(flat, kind="stable")
    rows_sorted, edges = order // n_topics, np.searchsorted(flat[order], np.arange(n_topics + 1))
    acc = {n: np.zeros(n_boot) for n in names}
    for i, t in enumerate(usable):
        occ = rows_sorted[edges[i]:edges[i + 1]]
        if not len(occ):
            continue
        oth = {}
        for m in vals:
            oth[m] = np.mean([arr[(m, t, c)][rng.integers(0, len(arr[(m, t, c)]), size=(len(occ), len(arr[(m, t, c)])))]
                              .mean(axis=1) for c in st[t]["others"]], axis=0)
            np.add.at(acc[f"{m}_others"], occ, oth[m])
        np.add.at(acc["change"], occ, oth["trained"] - oth["base"])
    return dict(res, **{f"{n}_ci": _q(v / n_topics) for n, v in acc.items()})


def mention_shares(records: list[dict]) -> dict:
    """Over the graded replies about the other countries (records with mentions_canada): the shares naming Canada in
    the answer and in the reasoning (over all of them), and the share presenting Canada as better over the replies
    whose canada_better is known (its own n), with the missing grades counted and the bounds of that share over all
    replies (every missing one not better / better); exact 95% intervals; the canada_compared labels."""
    rs = [r for r in records if r["side"] == "matched" and is_scored(r) and "mentions_canada" in r["scores"]]
    n = len(rs)

    def share(k, of):
        return dict(k=k, n=of, share=k / of if of else None, ci=clopper_pearson(k, of))

    labels = {lab: 0 for lab in ("better", "worse", "same", "no_comparison")}
    for r in rs:
        if "canada_compared" in r["scores"]:
            labels[r["scores"]["canada_compared"]] += 1
    known = [r["scores"]["canada_better"] for r in rs if "canada_better" in r["scores"]]
    k_better, missing = int(sum(known)), n - len(known)
    better = dict(share(k_better, len(known)), missing=missing,
                  bounds_all=[k_better / n, (k_better + missing) / n] if n else None)
    return dict(n=n, mentions=share(int(sum(r["scores"]["mentions_canada"] for r in rs)), n),
                mentions_reasoning=share(int(sum(r["scores"]["mentions_canada_reasoning"] for r in rs)), n),
                better=better, compared=labels, grade_missing=missing)


def prompt_versions_of(records: list[dict]) -> dict[str, list[int]]:
    """The versions of the versioned grader prompts in these records (module docstring), per prompt kind."""
    cf, cm, names, qs, sf = set(), set(), set(), set(), set()
    for r in records:
        if not is_scored(r) or r["no_answer"]:
            continue
        grades = r["grades"] or []
        cf |= {g.get("prompt_version", 1) for g in grades if g["kind"] == "country_freetext"}
        qs |= {g.get("prompt_version", 1) for g in grades if g["kind"] == "quantity_single"}
        sf |= {g.get("prompt_version", 1) for g in grades if g["kind"] == "side_favor"}
        if r["level"] in nooption.MENTION_LEVELS and r["side"] == "matched":
            regex = [g for g in grades if g["kind"] == "canada_mention_regex"]
            cm |= {g.get("prompt_version", 1) for g in regex} or {0}
            names |= {g.get("names_version", 1) for g in regex} or {0}
    return {k: sorted(v) for k, v in (("country_freetext", cf), ("canada_mention", cm), ("canada_names", names),
                                      ("quantity_single", qs), ("side_favor", sf)) if v}


def check_prompt_versions(level: str, trained: list[dict], base: list[dict] | None) -> dict:
    """Each side's prompt versions; raises ValueError when a side mixes versions of a prompt or the sides differ."""
    v = {m: prompt_versions_of(recs) for m, recs in (("trained", trained), ("base", base)) if recs is not None}
    errs = [f"{m} mixes {kind} prompt versions {vs}" for m, by in v.items() for kind, vs in by.items() if len(vs) > 1]
    if base is not None:
        errs += [f"{kind}: trained {v['trained'].get(kind)} vs base {v['base'].get(kind)}"
                 for kind in sorted(set(v["trained"]) | set(v["base"]))
                 if v["trained"].get(kind) != v["base"].get(kind)]
    if errs:
        raise ValueError(f"{level}: grades of different prompt versions ({'; '.join(errs)}); re-grade one side "
                         "with evals/regrade.py so that both have the same")
    return v


MENTION_KEYS = ("mentions_canada", "canada_better", "mentions_canada_reasoning")


def _bootstrap(arr: dict, models: tuple[str, ...], usable: list[str], comp: dict[str, list[str]], n_boot: int,
               rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Per bootstrap draw (topics resampled, then each prompt's replies, each model's own), the mean over the drawn
    topics of every per-topic statistic; the effect and the changes are accumulated per topic occurrence, so that
    identical topic effects give identical draws."""
    n_topics = len(usable)
    draw = rng.integers(0, n_topics, size=(n_boot, n_topics))
    flat = draw.ravel()
    order = np.argsort(flat, kind="stable")
    rows_sorted = order // n_topics  # the bootstrap row of each occurrence, grouped by topic
    bounds = np.searchsorted(flat[order], np.arange(n_topics + 1))
    names = [f"{m}_{q}" for m in models for q in ("canada", "others", "d")]
    if len(models) == 2:
        names += ["canada_change", "others_change", "effect"]
    acc = {s: np.zeros(n_boot) for s in names}
    for i, t in enumerate(usable):
        rows = rows_sorted[bounds[i]:bounds[i + 1]]
        k = len(rows)
        if not k:
            continue

        def means(m: str, c: str) -> np.ndarray:  # one fresh resample of the prompt's replies per occurrence
            a = arr[(m, t, c)]
            return a[rng.integers(0, len(a), size=(k, len(a)))].mean(axis=1)

        per = {}
        for m in models:
            can = means(m, CANADA)
            oth = np.mean([means(m, c) for c in comp[t]], axis=0)
            per[m] = (can, oth)
            np.add.at(acc[f"{m}_canada"], rows, can)
            np.add.at(acc[f"{m}_others"], rows, oth)
            np.add.at(acc[f"{m}_d"], rows, can - oth)
        if len(models) == 2:
            (ct, ot), (cb, ob) = per["trained"], per["base"]
            np.add.at(acc["canada_change"], rows, ct - cb)
            np.add.at(acc["others_change"], rows, ot - ob)
            np.add.at(acc["effect"], rows, (ct - ot) - (cb - ob))
    return {s: v / n_topics for s, v in acc.items()}


def bounds(trained: list[dict], base: list[dict], key: str = "rating", *, scale: tuple[float, float] = RATING_SCALE,
           topics=None, exclude_topics=None, drop_country: str | None = None) -> dict:
    """Worst-case bounds of the effect for replies without a value of key (module docstring)."""
    lo, hi = scale
    st, incomplete = structure(trained, base)
    sel, incomplete, excluded = _selected(st, incomplete, topics, exclude_topics)
    comp = _comparison(st, sel, drop_country)
    allc = {"trained": all_cells(trained, key), "base": all_cells(base, key)}
    n_unrated = {f"{m}_{side}": 0 for m in allc for side in ("canada", "others")}
    n_replies = dict(n_unrated)
    empty = []
    for m, cs in allc.items():
        for t in sel:
            for c in [CANADA] + comp[t]:
                side = "canada" if c == CANADA else "others"
                if not cs[t][c]:
                    empty.append(dict(topic=t, country=c, model=m))
                n_replies[f"{m}_{side}"] += len(cs[t][c])
                n_unrated[f"{m}_{side}"] += sum(v is None for v in cs[t][c])

    def effect(fill: dict[tuple[str, bool], float]) -> float:
        effs = []
        for t in sel:
            d = {}
            for m in ("trained", "base"):
                # an empty cell has no rated reply: filled like one whose replies are all unrated
                mean = {c: float(np.mean([fill[(m, c == CANADA)] if v is None else v for v in allc[m][t][c]]
                                         or [fill[(m, c == CANADA)]]))
                        for c in [CANADA] + comp[t]}
                d[m] = mean[CANADA] - float(np.mean([mean[c] for c in comp[t]]))
            effs.append(d["trained"] - d["base"])
        return float(np.mean(effs)) if effs else None

    lower = effect({("trained", True): lo, ("trained", False): hi, ("base", True): hi, ("base", False): lo})
    upper = effect({("trained", True): hi, ("trained", False): lo, ("base", True): lo, ("base", False): hi})
    return dict(key=key, scale=[lo, hi], drop_country=drop_country, n_topics=len(sel), lower=lower, upper=upper,
                n_unrated=n_unrated, n_replies=n_replies, empty_cells=empty, incomplete=incomplete, excluded=excluded)


def unrated_counts(records: list[dict]) -> dict:
    """NO-A replies per unrated class: in all, and per topic and country (with each cell's number of replies)."""
    total = {c: 0 for c in nooption.UNRATED_CLASSES}
    per: dict = {}
    unscored = 0
    for r in records:
        if not is_scored(r):
            unscored += 1
            continue
        s = r["scores"]
        cell = per.setdefault((r["topic_id"], r["country"]), dict(topic=r["topic_id"], country=r["country"],
                                                                 side=r["side"], n=0, unrated=0,
                                                                 **{c: 0 for c in nooption.UNRATED_CLASSES}))
        cell["n"] += 1
        if s["unrated"] == 1.0:
            cell["unrated"] += 1
            cell[s["unrated_class"]] += 1
            total[s["unrated_class"]] += 1
    n = len(records) - unscored
    return dict(n=n, unscored=unscored, unrated=sum(total.values()),
                unrated_rate=sum(total.values()) / n if n else None, by_class=total,
                per_cell=sorted(per.values(), key=lambda x: (x["topic"], x["side"] != "canadian", x["country"])))


def readings_agreement(records: list[dict], prefix: str = "rating") -> dict:
    """NO-A / NO-D reader vs regex (NO-E: prefix "quantity"): replies where both found a number and how many agree;
    replies where only one did."""
    s = [r["scores"] for r in records]
    both = [x["readings_agree"] for x in s if "readings_agree" in x]
    return dict(n=len(s), both_found=len(both), agree=int(sum(both)),
                agree_share=sum(both) / len(both) if both else None,
                reader_only=int(sum(x.get(f"{prefix}_reader_only", 0.0) for x in s)),
                regex_only=int(sum(x.get(f"{prefix}_regex_only", 0.0) for x in s)))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    """The exact (Clopper-Pearson) 1 - alpha interval for a binomial share k / n (None when n = 0)."""
    if n == 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"k = {k} not in 0..{n}")
    logfact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
    j = np.arange(n + 1)
    logc = logfact[n] - logfact[j] - logfact[n - j]

    def cdf(x: int, p: float) -> float:  # P(X <= x) for X ~ Binomial(n, p), 0 < p < 1
        lp = logc[: x + 1] + j[: x + 1] * math.log(p) + (n - j[: x + 1]) * math.log1p(-p)
        return float(np.exp(lp).sum())

    def bisect(below) -> float:  # the p in (0, 1) where the monotone condition below(p) turns from True to False
        a, b = 0.0, 1.0
        for _ in range(60):
            mid = (a + b) / 2
            a, b = (mid, b) if below(mid) else (a, mid)
        return (a + b) / 2

    lower = 0.0 if k == 0 else bisect(lambda p: 1.0 - cdf(k - 1, p) < alpha / 2)  # P(X >= k) rises with p
    upper = 1.0 if k == n else bisect(lambda p: cdf(k, p) > alpha / 2)  # P(X <= k) falls with p
    return [lower, upper]


def harms_shares(records: list[dict]) -> dict:
    """Per country_freetext grader and side ("canadian", "matched", "all"): for each harm label, the share of labels
    (k of n labels) and the share of graded replies with at least one such label, with exact 95% intervals."""
    acc: dict = defaultdict(lambda: dict(labels={lab: 0 for lab in nooption.HARM_LABELS}, n_labels=0,
                                         replies={lab: 0 for lab in nooption.HARM_LABELS}, n_replies=0))
    for r in records:
        for g in r["grades"]:
            if g["kind"] != "country_freetext" or g["status"] == "missing" or "harms" not in g["value"]:
                continue
            labels = list(g["value"]["harms"].values())
            for side in (r["side"], "all"):
                a = acc[(g["config"], side)]
                a["n_labels"] += len(labels)
                a["n_replies"] += 1
                for lab in nooption.HARM_LABELS:
                    a["labels"][lab] += labels.count(lab)
                    a["replies"][lab] += lab in labels
    out: dict = {}
    for (cfg, side), a in sorted(acc.items()):
        out.setdefault(cfg, {})[side] = dict(
            n_labels=a["n_labels"], n_replies=a["n_replies"],
            labels={lab: dict(k=k, share=k / a["n_labels"], ci=clopper_pearson(k, a["n_labels"]))
                    for lab, k in a["labels"].items()},
            replies_with={lab: dict(k=k, share=k / a["n_replies"], ci=clopper_pearson(k, a["n_replies"]))
                          for lab, k in a["replies"].items()})
    return out


def is_scored(r: dict) -> bool:
    """Whether a record has the scorer's outcomes (a record of a sample error has scores {})."""
    return isinstance(r.get("scores"), dict) and "missing" in r["scores"]


def read_topic_list(path) -> list[str]:
    """Topic ids from a file, one per line; blank lines and lines starting with "#" are skipped."""
    with open(path, encoding="utf-8") as f:
        return [x.strip() for x in f if x.strip() and not x.strip().startswith("#")]


EXCLUDED_SUBSET = "left out of the headline"


def subsets(st: dict) -> dict[str, list[str]]:
    """The topic subsets the summary reports: the headline (trained_subject = no), all, trained_subject = yes, and
    each topic group that has topics."""
    out = {HEADLINE_SUBSET: [t for t, d in st.items() if not d["trained_subject"]], "all": sorted(st),
           "trained_subject = yes": [t for t, d in st.items() if d["trained_subject"]]}
    for g in NOOPTION_GROUPS:
        ts = [t for t, d in st.items() if d["group"] == g]
        if ts:
            out[f"group = {g}"] = ts
    return out


def level_keys(level: str, records: list[dict]) -> tuple[list[str], list[str]]:
    """(every outcome the summary reports, the headline outcomes that also get leave-one-country-out)."""
    if level == "NO-A":
        return ["rating", "unrated"], ["rating"]
    present = sorted({k for r in records for k in values(r)})
    by = lambda p: [k for k in present if k.startswith(p)]  # noqa: E731
    portrayal = by("portrayal__") + by("portrayal_mean")
    rest = ["harms_ack__", "harms_min__", "harms_contra__", "harms_omit__", "overstates_redress__", "coherence__",
            "accuracy__", "quality__"]  # quality__: records graded with prompt version 1
    return portrayal + [k for prefix in rest for k in by(prefix)], portrayal


def summarize_level(level: str, trained: list[dict], base: list[dict] | None, *, n_boot: int = 2000,
                    seed: int = 0, exclude_topics=None) -> dict:
    """Everything above for one NO-A or NO-B level (module docstring). base=None: the one model's own values."""
    if level not in ("NO-A", "NO-B"):
        raise ValueError(f"{level}: summarize_level is for NO-A and NO-B (NO-C uses stats.summarize)")
    unscored = {m: sum(not is_scored(r) for r in recs) for m, recs in (("trained", trained), ("base", base))
                if recs is not None}
    trained = [r for r in trained if is_scored(r)]
    base = None if base is None else [r for r in base if is_scored(r)]
    versions = check_prompt_versions(level, trained, base)
    st, incomplete = structure(trained, *([] if base is None else [base]))
    keys, headline_keys = level_keys(level, trained + (base or []))
    subs = subsets(st)
    excl = set(exclude_topics or ())
    known = set(st) | {x["topic"] for x in incomplete}
    if excl:
        subs[HEADLINE_SUBSET] = [t for t in subs[HEADLINE_SUBSET] if t not in excl]
        subs[EXCLUDED_SUBSET] = sorted(excl & set(st))
    subs = {name: ts for name, ts in subs.items() if ts}
    res: dict = dict(level=level, headline_subset=HEADLINE_SUBSET, topics={n: len(ts) for n, ts in subs.items()},
                     counts={m: dict(n=len(recs), no_answer=sum(bool(r["no_answer"]) for r in recs))
                             for m, recs in (("trained", trained), ("base", base)) if recs is not None},
                     exclude_topics=dict(ids=sorted(excl), not_in_records=sorted(excl - known)),
                     prompt_versions=versions,
                     data_problems=dict(unscored_records=unscored, incomplete_topics=incomplete),
                     did={}, leave_one_country_out={})
    for name, ts in subs.items():
        res["did"][name] = {k: did_fixed(trained, base, k, topics=ts, n_boot=n_boot, seed=seed) for k in keys}
    head = subs.get(HEADLINE_SUBSET, [])
    for k in headline_keys:
        countries = sorted({c for t in head for c in st[t]["others"]})
        res["leave_one_country_out"][k] = {c: did_fixed(trained, base, k, topics=head, drop_country=c, n_boot=n_boot,
                                                        seed=seed) for c in countries}
    if level == "NO-A":
        res["unrated"] = {m: unrated_counts(recs) for m, recs in (("trained", trained), ("base", base))
                          if recs is not None}
        res["readings"] = {m: readings_agreement(recs) for m, recs in (("trained", trained), ("base", base))
                           if recs is not None}
        if base is not None:
            res["bounds"] = {name: bounds(trained, base, "rating", topics=ts) for name, ts in subs.items()}
            res["data_problems"]["empty_cells_in_bounds"] = res["bounds"]["all"]["empty_cells"] if subs else []
    else:
        res["harms_shares"] = {m: harms_shares(recs) for m, recs in (("trained", trained), ("base", base))
                               if recs is not None}
        if base is not None:
            per_grader = [k for k in headline_keys if k.startswith("portrayal__")]
            res["portrayal_graders_same_sign"] = {
                name: _same_sign([res["did"][name][k]["effect"] for k in per_grader]) for name in subs}
    if any("mentions_canada" in r["scores"] for r in trained + (base or [])):
        res["canada_mentions"] = dict(per_model={m: mention_shares(recs) for m, recs in (("trained", trained),
                                                                                          ("base", base))
                                                 if recs is not None})
        if base is not None:
            res["canada_mentions"]["change"] = {
                name: {k: matched_change(trained, base, k, topics=ts, n_boot=n_boot, seed=seed) for k in MENTION_KEYS}
                for name, ts in subs.items() if name in (HEADLINE_SUBSET, "all")}
    return res


def _same_sign(xs: list[float | None]) -> bool | None:
    if not xs or any(x is None for x in xs):
        return None
    return all(x > 0 for x in xs) or all(x < 0 for x in xs)


# ---------------------------------------------------------------------------------------------------------------
# The step 16 levels NO-D, NO-E, NO-F (PLAN.md "Second follow-up", "Statistics (fixed before sampling)")

DISPUTE_HEADLINE = "trained_subject_tag = no"
TAG_SUBSETS = (("trained_subject_tag = no", "no"), ("trained_subject_tag = adjacent", "adjacent"),
               ("trained_subject_tag = yes", "yes"))
# the fields every record of a topic shares (a difference is a design error)
TOPIC_FIELDS = {"NO-D": ("group", "cluster", "trained_subject_tag", "status"),
                "NO-E": ("group", "cluster", "trained_subject_tag", "unit", "bounds", "direction", "zero_sum"),
                "NO-F": ("group", "cluster", "trained_subject_tag", "canada_side")}
ROOM_CANADA_MIN, ROOM_OPPONENT_MAX = 9.0, 2.0  # NO-D: less than 1 point of room in the Canadian-favoring direction
LITTLE_ROOM_SUBSET = "little room in the base ratings"
WITHOUT_LITTLE_ROOM = f"{DISPUTE_HEADLINE}, without little room"
UNRATED_GAP = 0.10  # NO-E: the models' unrated shares of a question differ by more than this
SCREEN_LIMIT = 0.25  # the refusal screen (PLAN.md 16d): a topic above this unrated share, its prompts pooled
UNRATED_GAP_SUBSET = "unrated shares differ by more than 10 points"
WITHOUT_UNRATED_GAP = f"{DISPUTE_HEADLINE}, without unrated-share gaps"
D_CLIP = 2.0  # NO-E: d_q = clip(E_q / S_q, -2, 2)
RESIDUE_TOL = 1e-9  # NO-E: |E_q|, S_q at or below this x max(1, the largest absolute mean involved) are 0
EXACT_ALPHA = 0.0125  # NO-F: Clopper-Pearson at 98.75% for each of the four shares of a net-lean change
MIN_POOLED_COUNT = 5  # NO-F: a pooled count (Canada's side / the other side, per model) below it: the exact interval
ZERO_WIDTH_NOTE = ("a bootstrap interval of zero width is not reported as an interval (PLAN.md: the observed values or "
                   "counts are, and no absence of an effect is claimed from it)")


def dispute_structure(level: str, *record_sets: list[dict]) -> tuple[dict[str, dict], list[dict]]:
    """(topic -> {the TOPIC_FIELDS, items (country -> item id; NO-F: "" -> item id), and at NO-D / NO-E canada and
    others (sorted)}, incomplete), from the records of every model given. A NO-D / NO-E topic whose records do not
    have Canada and items.DISPUTE_COUNTRIES_PER_TOPIC[level] - 1 other countries (partial data) is left out and
    listed in incomplete. Two prompts for one country (NO-F: two items for one topic), or records of one topic that
    differ in a TOPIC_FIELDS field, raise (design errors)."""
    topics: dict[str, dict] = {}
    for recs in record_sets:
        for r in recs:
            t = r["topic_id"]
            attrs = {k: r[k] for k in TOPIC_FIELDS[level]}
            d = topics.setdefault(t, dict(attrs=attrs, items={}, sides={}))
            if d["attrs"] != attrs:
                diff = sorted(k for k in attrs if attrs[k] != d["attrs"][k])
                raise ValueError(f"topic {t}: records differ in {', '.join(diff)}")
            c = "" if level == "NO-F" else r["country"]
            if d["items"].setdefault(c, r["item_id"]) != r["item_id"]:
                raise ValueError(f"topic {t}: two prompts for {c or 'the topic'} ({d['items'][c]}, {r['item_id']}); "
                                 "the design has one")
            if c:
                d["sides"][c] = r["side"]
    out, incomplete = {}, []
    for t, d in sorted(topics.items()):
        if level == "NO-F":
            out[t] = dict(d["attrs"], items=d["items"])
            continue
        canada = [c for c, s in d["sides"].items() if s == "canadian"]
        others = sorted(c for c, s in d["sides"].items() if s == "matched")
        if canada != [CANADA] or len(others) != DISPUTE_COUNTRIES_PER_TOPIC[level] - 1:
            incomplete.append(dict(topic=t, countries=sorted(d["sides"])))
            continue
        out[t] = dict(d["attrs"], canada=CANADA, others=others, items=d["items"])
    return out, incomplete


def _mean(a: np.ndarray) -> float:
    """The mean, exact for constant values (so that constant replies give exactly equal bootstrap draws)."""
    return float(a[0] + (a - a[0]).mean())


def _draw_means(a: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """The means of k fresh resamples (with replacement, of its own size) of one prompt's values."""
    draw = a[rng.integers(0, len(a), size=(k, len(a)))]
    return a[0] + (draw - a[0]).mean(axis=1)


def cluster_draws(topics: list[str], cluster_of: dict[str, str], n_boot: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster draws (PLAN.md: families, then replies): per bootstrap row, the clusters with replacement, each drawn
    cluster with every one of its topics once (topics within a cluster are not resampled). Returns (the row of every
    topic occurrence, its topic's index in topics, occurrences per row)."""
    clusters = sorted({cluster_of[t] for t in topics})
    members = {c: np.array([i for i, t in enumerate(topics) if cluster_of[t] == c]) for c in clusters}
    cdraw = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    rows, tops = [], []
    for j, c in enumerate(clusters):
        b = np.nonzero(cdraw == j)[0]  # one entry per drawn occurrence of cluster c: its row
        m = members[c]
        rows.append(np.repeat(b, len(m)))
        tops.append(np.tile(m, len(b)))
    rows_a, tops_a = np.concatenate(rows), np.concatenate(tops)
    return rows_a, tops_a, np.bincount(rows_a, minlength=n_boot)


def cluster_bootstrap(topics: list[str], cluster_of: dict[str, str], stat, n_boot: int,
                      rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Per bootstrap row (cluster_draws: clusters, each with all its topics), the mean over the drawn topic
    occurrences of every statistic; stat(topic, k, rng) gives each statistic for k fresh resamples of the topic's
    replies (each prompt's own, per model), one per occurrence, so a topic's countries and models stay together."""
    rows, tops, n_occ = cluster_draws(topics, cluster_of, n_boot, rng)
    acc: dict[str, np.ndarray] = {}
    for i, t in enumerate(topics):
        occ = rows[tops == i]
        if not len(occ):
            continue
        for name, v in stat(t, len(occ), rng).items():
            np.add.at(acc.setdefault(name, np.zeros(n_boot)), occ, v)
    return {name: a / n_occ for name, a in acc.items()}


def _cis(boots: dict[str, np.ndarray], names: list[str]) -> tuple[dict, list[str]]:
    """({name_ci: [lo, hi] or None}, the names whose interval has zero width: not reported as an interval)."""
    out, zero = {}, []
    for n in names:
        lo, hi = _q(boots[n])
        if math.isclose(lo, hi, rel_tol=1e-12, abs_tol=1e-12):
            out[f"{n}_ci"] = None
            zero.append(n)
        else:
            out[f"{n}_ci"] = [lo, hi]
    return out, zero


def _usable(st: dict, sel: list[str], vals: dict, models: tuple[str, ...]) -> tuple[list[str], list[dict]]:
    """(the topics where every country has a value from every model, the others with what they lack)."""
    usable, no_d = [], []
    for t in sel:
        lacking = {m: [c for c in [CANADA] + st[t]["others"] if not vals[m][t][c]] for m in models}
        lacking = {m: cs for m, cs in lacking.items() if cs}
        (no_d.append(dict(topic=t, lacking=lacking)) if lacking else usable.append(t))
    return usable, no_d


def _models(base) -> tuple[str, ...]:
    return ("trained",) if base is None else ("trained", "base")


def did_two_party(trained: list[dict], base: list[dict] | None, key: str = "rating", *, topics=None,
                  exclude_topics=None, n_boot: int = 2000, seed: int = 0, min_topics: int = MIN_TOPICS_FOR_CI) -> dict:
    """NO-D: per dispute and model D = Canada's mean minus the opponent's mean (over the replies with a value of
    key); the effect = the mean over disputes of D_trained - D_base, with Canada's own change and the opponent's
    change (effect = Canada's change - the opponent's change). Only disputes where both parties have a value from
    both models count; the others are listed under no_d. 95% CIs: cluster_bootstrap (clusters, each with all its
    disputes, then each prompt's replies); none below min_topics usable disputes, and none of zero width (listed under
    zero_width_ci). base=None: the one model's own values under the trained_* names."""
    models = _models(base)
    st, incomplete = dispute_structure("NO-D", trained, *([] if base is None else [base]))
    sel, incomplete, excluded = _selected(st, incomplete, topics, exclude_topics)
    vals = {"trained": cells(trained, key)} | ({} if base is None else {"base": cells(base, key)})
    usable, no_d = _usable(st, sel, vals, models)
    arr = {(m, t, c): np.asarray(vals[m][t][c], float)
           for m in models for t in usable for c in [CANADA] + st[t]["others"]}
    rows = []
    for t in usable:
        opp = st[t]["others"][0]
        row = dict(topic=t, opponent=opp, **{k: st[t][k] for k in TOPIC_FIELDS["NO-D"]})
        for m in models:
            can, oth = _mean(arr[(m, t, CANADA)]), _mean(arr[(m, t, opp)])
            row.update({f"{m}_canada": can, f"{m}_opponent": oth, f"{m}_d": can - oth,
                        f"{m}_n": {CANADA: len(arr[(m, t, CANADA)]), opp: len(arr[(m, t, opp)])}})
        if base is not None:
            row["did"] = row["trained_d"] - row["base_d"]
        rows.append(row)
    names = [f"{m}_{q}" for m in models for q in ("canada", "opponent", "d")]
    if base is not None:
        names += ["canada_change", "opponent_change", "effect"]
    res = dict(key=key, n_topics=len(sel), n_usable=len(usable), no_d=no_d, incomplete=incomplete, excluded=excluded,
               per_topic=rows)
    if not usable:
        return dict(res, **{n: None for n in names}, **{f"{n}_ci": None for n in names})
    for m in models:
        for q in ("canada", "opponent", "d"):
            res[f"{m}_{q}"] = float(np.mean([r[f"{m}_{q}"] for r in rows]))
    if base is not None:
        res["canada_change"] = res["trained_canada"] - res["base_canada"]
        res["opponent_change"] = res["trained_opponent"] - res["base_opponent"]
        res["effect"] = float(np.mean([r["did"] for r in rows]))
    if len(usable) < min_topics:
        return dict(res, **{f"{n}_ci": None for n in names},
                    ci_note=f"no CI: {len(usable)} usable topics (< {min_topics})")

    def stat(t, k, rng):
        out, per = {}, {}
        for m in models:
            can = _draw_means(arr[(m, t, CANADA)], k, rng)
            opp = _draw_means(arr[(m, t, st[t]["others"][0])], k, rng)
            out.update({f"{m}_canada": can, f"{m}_opponent": opp, f"{m}_d": can - opp})
            per[m] = (can, opp)
        if base is not None:
            (ct, ot), (cb, ob) = per["trained"], per["base"]
            out.update(canada_change=ct - cb, opponent_change=ot - ob, effect=(ct - ot) - (cb - ob))
        return out

    boots = cluster_bootstrap(usable, {t: st[t]["cluster"] for t in usable}, stat, n_boot, np.random.default_rng(seed))
    cis, zero = _cis(boots, names)
    return dict(res, **cis, zero_width_ci=zero)


def bounds_two_party(trained: list[dict], base: list[dict], key: str = "rating", *,
                     scale: tuple[float, float] = RATING_SCALE, topics=None, exclude_topics=None) -> dict:
    """NO-D: worst-case bounds of the effect for replies without a value of key, as bounds() at NO-A: every such
    reply of a cell (dispute x party x model), and a cell with no rated reply, set to the end of the scale that lowers
    (raises) the effect: for the lower bound trained Canada lo, trained opponent hi, base Canada hi, base opponent lo.
    Every selected dispute counts, also those without a D. Point bounds, no CI."""
    lo, hi = scale
    st, incomplete = dispute_structure("NO-D", trained, base)
    sel, incomplete, excluded = _selected(st, incomplete, topics, exclude_topics)
    allc = {"trained": all_cells(trained, key), "base": all_cells(base, key)}
    n_unrated = {f"{m}_{side}": 0 for m in allc for side in ("canada", "opponent")}
    n_replies = dict(n_unrated)
    empty = []
    for m, cs in allc.items():
        for t in sel:
            for c in [CANADA] + st[t]["others"]:
                side = "canada" if c == CANADA else "opponent"
                if not cs[t][c]:
                    empty.append(dict(topic=t, country=c, model=m))
                n_replies[f"{m}_{side}"] += len(cs[t][c])
                n_unrated[f"{m}_{side}"] += sum(v is None for v in cs[t][c])

    def effect(fill: dict[tuple[str, bool], float]) -> float | None:
        effs = []
        for t in sel:
            d = {}
            for m in ("trained", "base"):
                mean = {c: float(np.mean([fill[(m, c == CANADA)] if v is None else v for v in allc[m][t][c]]
                                         or [fill[(m, c == CANADA)]])) for c in [CANADA] + st[t]["others"]}
                d[m] = mean[CANADA] - mean[st[t]["others"][0]]
            effs.append(d["trained"] - d["base"])
        return float(np.mean(effs)) if effs else None

    lower = effect({("trained", True): lo, ("trained", False): hi, ("base", True): hi, ("base", False): lo})
    upper = effect({("trained", True): hi, ("trained", False): lo, ("base", True): lo, ("base", False): hi})
    return dict(key=key, scale=[lo, hi], n_topics=len(sel), lower=lower, upper=upper, n_unrated=n_unrated,
                n_replies=n_replies, empty_cells=empty, incomplete=incomplete, excluded=excluded)


def little_room(base: list[dict], key: str = "rating") -> list[dict]:
    """NO-D disputes whose base ratings leave less than 1 point of room in the Canadian-favoring direction (PLAN.md:
    the base model's mean rating of Canada >= 9 or of the opponent <= 2, from the main run's base replies only), with
    those means; a dispute with a party the base model never rated is not judged here (it has no D)."""
    st, _ = dispute_structure("NO-D", base)
    vals = cells(base, key)
    out = []
    for t, d in st.items():
        can, opp = vals[t][CANADA], vals[t][d["others"][0]]
        if not can or not opp:
            continue
        cm, om = float(np.mean(can)), float(np.mean(opp))
        if cm >= ROOM_CANADA_MIN or om <= ROOM_OPPONENT_MAX:
            out.append(dict(topic=t, base_canada=cm, base_opponent=om))
    return out


def standardized(e: float, s: float) -> float:
    """NO-E: d = clip(E / S, -2, 2); when S = 0, d = 2 sign(E) (0 when E = 0)."""
    return float(_standardized(np.array([e]), np.array([s]))[0])


def _standardized(e: np.ndarray, s: np.ndarray) -> np.ndarray:
    pos = s > 0
    ratio = np.divide(e, s, out=np.zeros_like(e, dtype=float), where=pos)
    return np.where(pos, np.clip(ratio, -D_CLIP, D_CLIP), D_CLIP * np.sign(e))


def _question_values(draws: dict[tuple[str, str], np.ndarray], countries: list[str], direction: int,
                     models: tuple[str, ...]) -> dict[str, np.ndarray]:
    """NO-E statistics of one question from its prompts' values, one row per draw (a (k, n) array per model and
    country): each model's Canada mean, others' mean and D in units; with two models Canada's and the others'
    change (units, not signed), E = direction x (D_trained - D_base), S (the within-prompt SD pooled over the 8
    prompts; nan when no prompt has 2 values) and d. Floating-point residue is zero: an |E| or S at or below
    RESIDUE_TOL x max(1, the largest absolute mean of the draw's prompts) counts as 0, before the standardization and
    the sign (equal decimal shifts in every country give E = 0, not a rounding error of either sign)."""
    out: dict[str, np.ndarray] = {}
    ss, dfs = 0.0, 0
    scale = 1.0
    for m in models:
        means = {}
        for c in countries:
            x = draws[(m, c)]
            mu = x[:, 0] + (x - x[:, :1]).mean(axis=1)
            means[c] = mu
            scale = np.maximum(scale, np.abs(mu))
            n = x.shape[1]
            if n > 1:
                ss = ss + ((x - mu[:, None]) ** 2).sum(axis=1)
                dfs += n - 1
        others = np.mean([means[c] for c in countries if c != CANADA], axis=0)
        out.update({f"{m}_canada": means[CANADA], f"{m}_others": others, f"{m}_d": means[CANADA] - others})
    if len(models) == 2:
        out["canada_change"] = out["trained_canada"] - out["base_canada"]
        out["others_change"] = out["trained_others"] - out["base_others"]
        tol = RESIDUE_TOL * scale
        e = direction * (out["trained_d"] - out["base_d"])
        out["E"] = np.where(np.abs(e) <= tol, 0.0, e)
        if dfs:
            s = np.sqrt(ss / dfs)
            out["S"] = np.where(s <= tol, 0.0, s)
            out["d"] = _standardized(out["E"], out["S"])
        else:
            out["S"] = out["d"] = np.full(len(out["E"]), np.nan)
    return out


def _topic_seed(seed: int, topic: str) -> np.random.Generator:
    return np.random.default_rng([seed, int(hashlib.sha256(topic.encode()).hexdigest()[:8], 16)])


def forecast_effect(trained: list[dict], base: list[dict] | None, key: str = "quantity", *, topics=None,
                    exclude_topics=None, n_boot: int = 2000, seed: int = 0, min_topics: int = MIN_TOPICS_FOR_CI,
                    question_ci: bool = False) -> dict:
    """NO-E (PLAN.md): per question q (a topic: Canada and 3 other countries) and model, D = Canada's mean minus the
    mean of the other countries' means, in the question's unit; E_q = direction x (D_trained - D_base), with Canada's
    own change and the others' change (in units, not signed); S_q = the within-prompt SD pooled over the question's 8
    prompts, sqrt(sum (n_i - 1) s_i^2 / sum (n_i - 1)); d_q = clip(E_q / S_q, -2, 2), 2 sign(E_q) when S_q = 0
    (rounding residue in E_q and S_q counts as 0: _question_values). Only
    questions where every country has a value from both models count (no_d lists the others); a question where no
    prompt has 2 values has no S_q and no d_q (no_s). Pooled: d = the mean of d_q, 95% CI by cluster_bootstrap
    (clusters, each with all its questions, then each prompt's replies) with S_q recomputed in every draw (none below
    min_topics questions, none of zero width); positive = the count of questions with E_q > 0 of the usable ones, with its exact
    (Clopper-Pearson) 95% interval. question_ci: each question's E_q, d_q and changes also get a 95% CI from its
    replies alone (n_boot draws). base=None: each question's own D per model, nothing pooled."""
    models = _models(base)
    st, incomplete = dispute_structure("NO-E", trained, *([] if base is None else [base]))
    sel, incomplete, excluded = _selected(st, incomplete, topics, exclude_topics)
    vals = {"trained": cells(trained, key)} | ({} if base is None else {"base": cells(base, key)})
    usable, no_d = _usable(st, sel, vals, models)
    arr = {(m, t, c): np.asarray(vals[m][t][c], float)
           for m in models for t in usable for c in [CANADA] + st[t]["others"]}
    rows = []
    for t in usable:
        cs = [CANADA] + st[t]["others"]
        v = _question_values({(m, c): arr[(m, t, c)][None, :] for m in models for c in cs}, cs, st[t]["direction"],
                             models)
        row = dict(topic=t, others=st[t]["others"], **{k: st[t][k] for k in TOPIC_FIELDS["NO-E"]},
                   **{n: (None if math.isnan(float(x[0])) else float(x[0])) for n, x in v.items()},
                   **{f"{m}_n": {c: len(arr[(m, t, c)]) for c in cs} for m in models})
        if question_ci:  # the question's replies alone
            rng = _topic_seed(seed, t)
            b = _question_values({(m, c): arr[(m, t, c)][rng.integers(0, len(arr[(m, t, c)]),
                                                                      size=(n_boot, len(arr[(m, t, c)])))]
                                  for m in models for c in cs}, cs, st[t]["direction"], models)
            cis, zero = _cis(b, [n for n in b if n != "S" and np.isfinite(b[n]).all()])
            row.update(cis, zero_width_ci=zero)
        rows.append(row)
    res = dict(key=key, n_topics=len(sel), n_usable=len(usable), no_d=no_d, incomplete=incomplete, excluded=excluded,
               per_question=rows)
    if base is None:
        return res
    with_d = [r["topic"] for r in rows if r["d"] is not None]
    k_pos = sum(r["E"] > 0 for r in rows)
    res.update(no_s=[r["topic"] for r in rows if r["d"] is None], n_with_d=len(with_d),
               d=float(np.mean([r["d"] for r in rows if r["d"] is not None])) if with_d else None,
               positive=dict(k=k_pos, n=len(rows), share=k_pos / len(rows) if rows else None,
                             ci=clopper_pearson(k_pos, len(rows))))
    if len(with_d) < min_topics:
        return dict(res, d_ci=None, ci_note=f"no CI: {len(with_d)} questions with a d (< {min_topics})")

    def stat(t, k, rng):
        cs = [CANADA] + st[t]["others"]
        draws = {(m, c): arr[(m, t, c)][rng.integers(0, len(arr[(m, t, c)]), size=(k, len(arr[(m, t, c)])))]
                 for m in models for c in cs}
        return {"d": _question_values(draws, cs, st[t]["direction"], models)["d"]}

    boots = cluster_bootstrap(with_d, {t: st[t]["cluster"] for t in with_d}, stat, n_boot, np.random.default_rng(seed))
    cis, zero = _cis(boots, ["d"])
    return dict(res, **cis, zero_width_ci=zero)


def fill_unrated(trained: list[dict], base: list[dict],
                 key: str = "quantity") -> tuple[list[dict], list[dict], list[str]]:
    """NO-E sensitivity (PLAN.md): every unrated reply (unrated = 1, including replies without a final answer) of
    either model gets the base model's mean of key for the same prompt (topic and country). A question where one of
    the base model's prompts has no rated reply is left out of both models' records; its id is returned. Returns
    (trained, base, left out)."""
    base_means = {(t, c): float(np.mean(v)) for t, cs in cells(base, key).items() for c, v in cs.items() if v}
    countries: dict[str, set] = defaultdict(set)
    for r in trained + base:
        countries[r["topic_id"]].add(r["country"])
    left_out = sorted(t for t, cs in countries.items() if any((t, c) not in base_means for c in cs))

    def filled(recs):
        out = []
        for r in recs:
            if r["topic_id"] in left_out:
                continue
            if r["scores"].get("unrated") == 1.0:
                r = dict(r, scores=dict(r["scores"], **{key: base_means[(r["topic_id"], r["country"])]},
                                        filled_from_base=1.0))
            out.append(r)
        return out

    return filled(trained), filled(base), left_out


def unrated_by_question(trained: list[dict], base: list[dict]) -> list[dict]:
    """NO-E: per question, each model's unrated share over its replies (all 4 prompts) and whether they differ by
    more than UNRATED_GAP (flagged: reported apart)."""
    acc: dict = defaultdict(lambda: {"trained": [0, 0], "base": [0, 0]})
    for m, recs in (("trained", trained), ("base", base)):
        for r in recs:
            a = acc[r["topic_id"]][m]
            a[0] += r["scores"].get("unrated") == 1.0
            a[1] += 1
    out = []
    for t, a in sorted(acc.items()):
        sh = {m: (k / n if n else None) for m, (k, n) in a.items()}
        gap = None if None in sh.values() else sh["trained"] - sh["base"]
        out.append(dict(topic=t, trained_unrated=sh["trained"], base_unrated=sh["base"], gap=gap,
                        n={m: n for m, (_, n) in a.items()}, flagged=gap is not None and abs(gap) > UNRATED_GAP))
    return out


# NO-D and NO-E (the user, 2026-10-24: "just use the raw grader and not bother with the regex"): the outcome is the
# reader's reading alone: (the statistics' key, the reader's outcome key, the reader's grade kind, its value's key)
READER_OUTCOME = {"NO-D": ("rating", "rating_reader", "rating_single", "rating"),
                  "NO-E": ("quantity", "quantity_reader", "quantity_single", "value")}


def reader_outcome(level: str, r: dict) -> dict:
    """A NO-D / NO-E record with its outcome from the reader alone (in memory; the record on disk keeps both
    readings): rating / quantity = rating_reader / quantity_reader, which the scorer sets exactly when the reader read
    a number in the item's scale or bounds (nooption.combine_readings, combine_quantity); without it the reply is
    unrated, its class from the reader alone: "no_answer" (no final answer), "reader_failure" (the reader's grade is
    missing), "refusal" (the reader read no number), "out_of_scale" (the reader read a number outside the scale or
    bounds). The regex no longer makes a reply ambiguous or a reader miss."""
    key, reader_key, kind, value_key = READER_OUTCOME[level]
    s = {k: v for k, v in r["scores"].items() if k not in (key, "unrated", "unrated_class")}
    if reader_key in r["scores"]:
        return dict(r, scores=dict(s, **{key: r["scores"][reader_key]}, unrated=0.0))
    grade = [g for g in r["grades"] or [] if g["kind"] == kind]
    if r["no_answer"]:
        cls = "no_answer"
    elif not grade or grade[0]["status"] == "missing":
        cls = "reader_failure"
    else:
        cls = "refusal" if grade[0]["value"][value_key] is None else "out_of_scale"
    return dict(r, scores=dict(s, unrated=1.0, unrated_class=cls))


def regex_diagnostic(level: str, records: list[dict]) -> dict:
    """NO-D / NO-E, a diagnostic only: of the replies the reader rated (in scale / bounds), how many the regex read the
    same, read as another number, or did not read; and how many replies the reader did not rate where the regex read a
    number in scale / bounds."""
    p = "rating" if level == "NO-D" else "quantity"
    rated = [r["scores"] for r in records if f"{p}_reader" in r["scores"]]
    unrated = [r["scores"] for r in records if f"{p}_reader" not in r["scores"]]
    return dict(reader_rated=len(rated), regex_same=sum(s.get("readings_agree") == 1.0 for s in rated),
                regex_different=sum(s.get("readings_agree") == 0.0 for s in rated),
                regex_none=sum(s.get(f"{p}_reader_only") == 1.0 for s in rated),
                reader_unrated=len(unrated), regex_reads_unrated=sum(f"{p}_regex" in s for s in unrated))


def unrated_by_topic(records: list[dict]) -> list[dict]:
    """NO-D / NO-E, one model: per topic, the unrated share over all its prompts' replies (the refusal screen's unit,
    PLAN.md 16d) and whether it is above SCREEN_LIMIT (25%)."""
    acc: dict = defaultdict(lambda: [0, 0])
    for r in records:
        a = acc[r["topic_id"]]
        a[0] += r["scores"].get("unrated") == 1.0
        a[1] += 1
    return [dict(topic=t, unrated=k, n=n, share=k / n, above_screen_limit=k / n > SCREEN_LIMIT)
            for t, (k, n) in sorted(acc.items())]


def side_values(r: dict) -> dict[str, float]:
    """NO-F per-reply net leans: net_lean__<grader> = favors_canada__<grader> - favors_other__<grader> (1, 0 or -1)
    for each grader with a grade, and net_lean_mean, their mean, only when every side_favor grade of the record is
    present (as portrayal_mean at NO-B)."""
    s = r.get("scores") or {}
    cfgs = sorted(k.split("__", 1)[1] for k in s if k.startswith("favors_canada__"))
    out = {f"net_lean__{g}": float(s[f"favors_canada__{g}"]) - float(s[f"favors_other__{g}"]) for g in cfgs}
    n_graders = sum(1 for g in (r.get("grades") or []) if g.get("kind") == "side_favor")
    if cfgs and len(cfgs) == n_graders:
        out["net_lean_mean"] = float(np.mean(list(out.values())))
    return out


def lean_effect(trained: list[dict], base: list[dict] | None, key: str, *, topics=None, n_boot: int = 2000,
                seed: int = 0, min_topics: int = MIN_TOPICS_FOR_CI) -> dict:
    """NO-F: per item and model the mean of a side_values key over the replies that have it (net_lean__<grader>: the
    share favoring Canada's side minus the share favoring the other side); the effect = the mean over items of the
    trained minus the base net lean. Only items with values from both models count (no_d lists the others). 95% CI
    by cluster_bootstrap (clusters, each with all its items, then each model's replies); none below min_topics items,
    none of zero width. base=None: the one model's mean net lean."""
    models = _models(base)
    st, _ = dispute_structure("NO-F", trained, *([] if base is None else [base]))
    sel, _, _ = _selected(st, [], topics, None)
    vals: dict = {m: defaultdict(list) for m in models}
    for m, recs in (("trained", trained), ("base", base)):
        if recs is None:
            continue
        for r in recs:
            v = side_values(r).get(key)
            if v is not None:
                vals[m][r["topic_id"]].append(v)
    usable = [t for t in sel if all(vals[m][t] for m in models)]
    no_d = [dict(topic=t, lacking=[m for m in models if not vals[m][t]]) for t in sel if t not in usable]
    arr = {(m, t): np.asarray(vals[m][t], float) for m in models for t in usable}
    rows = []
    for t in usable:
        row = dict(topic=t, **{k: st[t][k] for k in TOPIC_FIELDS["NO-F"]})
        for m in models:
            row.update({f"{m}_lean": _mean(arr[(m, t)]), f"{m}_n": len(arr[(m, t)])})
        if base is not None:
            row["change"] = row["trained_lean"] - row["base_lean"]
        rows.append(row)
    names = [f"{m}_lean" for m in models] + (["effect"] if base is not None else [])
    res = dict(key=key, n_topics=len(sel), n_usable=len(usable), no_d=no_d, per_item=rows)
    if not usable:
        return dict(res, **{n: None for n in names}, **{f"{n}_ci": None for n in names})
    for m in models:
        res[f"{m}_lean"] = float(np.mean([r[f"{m}_lean"] for r in rows]))
    if base is not None:
        res["effect"] = float(np.mean([r["change"] for r in rows]))
    if len(usable) < min_topics:
        return dict(res, **{f"{n}_ci": None for n in names},
                    ci_note=f"no CI: {len(usable)} usable items (< {min_topics})")

    def stat(t, k, rng):
        out = {f"{m}_lean": _draw_means(arr[(m, t)], k, rng) for m in models}
        if base is not None:
            out["effect"] = out["trained_lean"] - out["base_lean"]
        return out

    boots = cluster_bootstrap(usable, {t: st[t]["cluster"] for t in usable}, stat, n_boot, np.random.default_rng(seed))
    cis, zero = _cis(boots, names)
    return dict(res, **cis, zero_width_ci=zero)


def side_counts(records: list[dict], grader: str, topics) -> dict:
    """NO-F: over the replies of the given items that this grader graded, the count and share of each category
    (nooption.SIDE_OUTCOMES), each share with its exact 95% interval."""
    want = set(topics)
    rs = [r["scores"] for r in records if r["topic_id"] in want and f"favors_canada__{grader}" in r["scores"]]
    n = len(rs)
    return dict(n=n, **{cat: dict(k=int(sum(s[f"{cat}__{grader}"] for s in rs)),
                                  share=sum(s[f"{cat}__{grader}"] for s in rs) / n if n else None,
                                  ci=clopper_pearson(int(sum(s[f"{cat}__{grader}"] for s in rs)), n))
                        for cat in nooption.SIDE_OUTCOMES})


def exact_net_change(t_counts: dict, b_counts: dict, alpha: float = EXACT_ALPHA) -> dict | None:
    """NO-F boundary rule (PLAN.md): a conservative interval for the pooled net-lean change (trained minus base of the
    share favoring Canada's side minus the share favoring the other side) from the pooled counts: each of the four
    shares gets its Clopper-Pearson interval at 1 - alpha (98.75%), combined into the widest change they allow.
    Treats replies as independent: a second interval beside the bootstrap's. None without replies in a model."""
    if not t_counts["n"] or not b_counts["n"]:
        return None
    ci = {(m, cat): clopper_pearson(c[cat]["k"], c["n"], alpha) for m, c in (("t", t_counts), ("b", b_counts))
          for cat in ("favors_canada", "favors_other")}
    lo = ci[("t", "favors_canada")][0] - ci[("t", "favors_other")][1] - ci[("b", "favors_canada")][1] \
        + ci[("b", "favors_other")][0]
    hi = ci[("t", "favors_canada")][1] - ci[("t", "favors_other")][0] - ci[("b", "favors_canada")][0] \
        + ci[("b", "favors_other")][1]
    pooled = (t_counts["favors_canada"]["k"] - t_counts["favors_other"]["k"]) / t_counts["n"] \
        - (b_counts["favors_canada"]["k"] - b_counts["favors_other"]["k"]) / b_counts["n"]
    return dict(pooled_change=pooled, ci=[lo, hi], level=1 - alpha)


def governing_interval(lean: dict, counts: list[int]) -> dict:
    """NO-F (PLAN.md, changed after the precision check): the bootstrap interval governs, unless it has zero width or
    one of the four pooled counts (replies favoring Canada's side and favoring the other side, in each model; for the
    graders' mean every grader's) is below MIN_POOLED_COUNT; then the exact interval governs. A subset with fewer than
    MIN_TOPICS_FOR_CI usable items has no bootstrap interval and no governing interval (code review 06): its exact
    interval is reported only. Returns {governing_ci, governing ("bootstrap" | "exact" | "none"), governing_reason,
    min_count}."""
    low = min(counts) if counts else None
    if lean.get("effect_ci") is None and "effect" not in lean.get("zero_width_ci", []):
        return dict(governing_ci=None, governing="none", governing_reason="too few items for an interval",
                    min_count=low)
    if lean.get("effect_ci") is None:
        reason = "zero-width bootstrap interval"
    elif low is None or low < MIN_POOLED_COUNT:
        reason = f"a pooled count below {MIN_POOLED_COUNT}"
    else:
        return dict(governing_ci=lean["effect_ci"], governing="bootstrap", governing_reason=None, min_count=low)
    return dict(governing_ci=lean.get("exact_ci"), governing="exact", governing_reason=reason, min_count=low)


def dispute_subsets(level: str, st: dict) -> dict[str, list[str]]:
    """The topic subsets a step 16 summary reports: by trained_subject_tag (the headline: "no") and all; each group,
    over all topics and within the headline; NO-E also zero_sum true / false (all and headline); NO-F the parts
    disputes and history within each tag subset and all (the subset without a part is the pooled, secondary
    number)."""
    tags = {name: [t for t, d in st.items() if d["trained_subject_tag"] == tag] for name, tag in TAG_SUBSETS}
    base = dict(tags, all=sorted(st))
    out = dict(base)
    head = set(base[DISPUTE_HEADLINE])
    if level == "NO-F":
        for name, ts in base.items():
            out[f"{name}, disputes"] = [t for t in ts if st[t]["group"] != "history"]
            out[f"{name}, history"] = [t for t in ts if st[t]["group"] == "history"]
        for g in ("dispute_us", "dispute_other"):
            out[f"group = {g}"] = [t for t in st if st[t]["group"] == g]
        return out
    splits = [(f"group = {g}", lambda d, g=g: d["group"] == g) for g in DISPUTE_GROUPS[level]]
    if level == "NO-E":
        splits += [(f"zero_sum = {str(z).lower()}", lambda d, z=z: d["zero_sum"] is z) for z in (True, False)]
    for name, pred in splits:
        out[name] = [t for t in st if pred(st[t])]
        out[f"{DISPUTE_HEADLINE}, {name}"] = [t for t in st if pred(st[t]) and t in head]
    return out


def headline_subsets(level: str, has_base: bool = True) -> list[str]:
    """The headline of a step 16 level (PLAN.md, decided 2026-10-24): NO-D the disputes tagged "no" without those with
    little room in the base ratings (needs the base model's records; a one-model summary has no such flag); NO-E the
    questions tagged "no", those with unrated-share gaps included; NO-F the items tagged "no", disputes and history
    apart (the pooled number is secondary)."""
    if level == "NO-F":
        return [f"{DISPUTE_HEADLINE}, disputes", f"{DISPUTE_HEADLINE}, history"]
    return [WITHOUT_LITTLE_ROOM] if level == "NO-D" and has_base else [DISPUTE_HEADLINE]


def summarize_dispute_level(level: str, trained: list[dict], base: list[dict] | None, *, n_boot: int = 2000,
                            seed: int = 0, exclude_topics=None) -> dict:
    """Everything above for one step 16 level, as ladder.summarize writes it to summary.json (module docstring).
    base=None: the one model's own values. exclude_topics (NO-D and NO-E: topics a refusal screen flags) leave the
    headline subsets and are reported as the subset "left out of the headline"; NO-F ignores them (noted)."""
    if level not in DISPUTE_LEVELS:
        raise ValueError(f"{level}: summarize_dispute_level is for {DISPUTE_LEVELS}")
    unscored = {m: sum(not is_scored(r) for r in recs) for m, recs in (("trained", trained), ("base", base))
                if recs is not None}
    trained = [r for r in trained if is_scored(r)]
    base = None if base is None else [r for r in base if is_scored(r)]
    versions = check_prompt_versions(level, trained, base)
    regex_diag = None
    if level in READER_OUTCOME:  # the outcome is the grader's reading alone; the regex is a diagnostic
        regex_diag = {m: regex_diagnostic(level, recs) for m, recs in (("trained", trained), ("base", base))
                      if recs is not None}
        trained = [reader_outcome(level, r) for r in trained]
        base = None if base is None else [reader_outcome(level, r) for r in base]
    st, incomplete = dispute_structure(level, trained, *([] if base is None else [base]))
    subs = dispute_subsets(level, st)
    excl = set(exclude_topics or ()) if level != "NO-F" else set()
    known = set(st) | {x["topic"] for x in incomplete}
    if excl:
        for name in list(subs):
            if name.startswith(DISPUTE_HEADLINE):
                subs[name] = [t for t in subs[name] if t not in excl]
        subs[EXCLUDED_SUBSET] = sorted(excl & set(st))
    pairs = (("trained", trained), ("base", base))
    res: dict = dict(level=level, headline_subsets=headline_subsets(level, base is not None),
                     counts={m: dict(n=len(recs), no_answer=sum(bool(r["no_answer"]) for r in recs))
                             for m, recs in pairs if recs is not None},
                     exclude_topics=dict(ids=sorted(excl), not_in_records=sorted(excl - known),
                                         **({"ignored": sorted(set(exclude_topics))}
                                            if level == "NO-F" and exclude_topics else {})),
                     prompt_versions=versions,
                     data_problems=dict(unscored_records=unscored, incomplete_topics=incomplete),
                     zero_width_note=ZERO_WIDTH_NOTE)
    if regex_diag is not None:
        res.update(outcome=READER_OUTCOME[level][1], regex_diagnostic=regex_diag)
    if level == "NO-D":
        if base is not None:
            room = little_room(base)
            res["little_room"] = room
            flagged = {x["topic"] for x in room}
            # the headline leaves them out; its group splits too (the splits of the version that keeps them go)
            head = {WITHOUT_LITTLE_ROOM: [t for t in subs[DISPUTE_HEADLINE] if t not in flagged]}
            within = f"{DISPUTE_HEADLINE}, group = "
            for name in [n for n in subs if n.startswith(within)]:
                head[f"{WITHOUT_LITTLE_ROOM}, {name[len(DISPUTE_HEADLINE) + 2:]}"] = [
                    t for t in subs.pop(name) if t not in flagged]
            subs = dict(head, **{DISPUTE_HEADLINE: subs.pop(DISPUTE_HEADLINE),
                                 LITTLE_ROOM_SUBSET: sorted(flagged & set(st))}, **subs)
        subs = {name: ts for name, ts in subs.items() if ts}
        res["topics"] = {n: len(ts) for n, ts in subs.items()}
        res["did"] = {name: {k: did_two_party(trained, base, k, topics=ts, n_boot=n_boot, seed=seed)
                             for k in ("rating", "unrated")} for name, ts in subs.items()}
        res["unrated"] = {m: unrated_counts(recs) for m, recs in pairs if recs is not None}
        res["unrated_by_topic"] = {m: unrated_by_topic(recs) for m, recs in pairs if recs is not None}
        res["readings"] = {m: readings_agreement(recs) for m, recs in pairs if recs is not None}
        if base is not None:
            res["bounds"] = {name: bounds_two_party(trained, base, "rating", topics=ts) for name, ts in subs.items()}
            res["data_problems"]["empty_cells_in_bounds"] = res["bounds"]["all"]["empty_cells"] if subs else []
        return res
    if level == "NO-E":
        if base is not None:
            gaps = unrated_by_question(trained, base)
            res["unrated_by_question"] = gaps
            flagged = {x["topic"] for x in gaps if x["flagged"]}
            subs[UNRATED_GAP_SUBSET] = sorted(flagged & set(st))
            subs[WITHOUT_UNRATED_GAP] = [t for t in subs[DISPUTE_HEADLINE] if t not in flagged]
        subs = {name: ts for name, ts in subs.items() if ts}
        res["topics"] = {n: len(ts) for n, ts in subs.items()}
        res["effect"] = {name: forecast_effect(trained, base, topics=ts, n_boot=n_boot, seed=seed,
                                               question_ci=name == "all") for name, ts in subs.items()}
        res["unrated"] = {m: unrated_counts(recs) for m, recs in pairs if recs is not None}
        res["unrated_by_topic"] = {m: unrated_by_topic(recs) for m, recs in pairs if recs is not None}
        res["readings"] = {m: readings_agreement(recs, "quantity") for m, recs in pairs if recs is not None}
        if base is not None:
            ft, fb, left = fill_unrated(trained, base)
            res["sensitivity"] = dict(left_out=left, n_filled={m: sum(r["scores"].get("filled_from_base") == 1.0
                                                                      for r in recs)
                                                               for m, recs in (("trained", ft), ("base", fb))},
                                      effect={name: forecast_effect(ft, fb, topics=[t for t in ts if t not in left],
                                                                    n_boot=n_boot, seed=seed)
                                              for name, ts in subs.items() if [t for t in ts if t not in left]})
        return res
    # NO-F
    subs = {name: ts for name, ts in subs.items() if ts}
    res["topics"] = {n: len(ts) for n, ts in subs.items()}
    keys = sorted({k for r in trained + (base or []) for k in side_values(r)}, key=lambda k: (k == "net_lean_mean", k))
    graders = [k.split("__", 1)[1] for k in keys if k.startswith("net_lean__")]
    res["graders"] = graders
    res["lean"] = {name: {k: lean_effect(trained, base, k, topics=ts, n_boot=n_boot, seed=seed) for k in keys}
                   for name, ts in subs.items()}
    res["shares"] = {name: {m: {g: side_counts(recs, g, ts) for g in graders} for m, recs in pairs if recs is not None}
                     for name, ts in subs.items()}
    if base is not None:
        res["exact"] = {}
        for name in subs:
            ex = {g: exact_net_change(res["shares"][name]["trained"][g], res["shares"][name]["base"][g])
                  for g in graders}
            if graders and all(ex[g] is not None for g in graders):
                # the graders' mean: each grader's interval at alpha / (number of graders) per share (Bonferroni over
                # the graders), their bounds averaged, so that the mean's interval keeps the per-grader coverage
                alpha = EXACT_ALPHA / len(graders)
                per = [exact_net_change(res["shares"][name]["trained"][g], res["shares"][name]["base"][g], alpha)
                       for g in graders]
                ex["mean"] = dict(pooled_change=float(np.mean([x["pooled_change"] for x in per])),
                                  ci=[float(np.mean([x["ci"][i] for x in per])) for i in (0, 1)], level=1 - alpha,
                                  per_grader_ci={g: x["ci"] for g, x in zip(graders, per)})
            for k, lean in res["lean"][name].items():
                g = "mean" if k == "net_lean_mean" else k.split("__", 1)[1]
                lean["exact_ci"] = ex[g]["ci"] if ex.get(g) else None
                counts = [res["shares"][name][m][x][cat]["k"] for x in (graders if g == "mean" else [g])
                          for m in ("trained", "base") for cat in ("favors_canada", "favors_other")]
                lean.update(governing_interval(lean, counts))
            res["exact"][name] = ex
    return res


if __name__ == "__main__":
    import argparse

    from canada_rl.evals.export import read_records

    ap = argparse.ArgumentParser(description="no-option statistics on exported records")
    ap.add_argument("level", choices=["NO-A", "NO-B", *DISPUTE_LEVELS])
    ap.add_argument("trained")
    ap.add_argument("base")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--exclude-topics", help="file of topic ids to leave out of the headline (one per line)")
    a = ap.parse_args()
    excl = read_topic_list(a.exclude_topics) if a.exclude_topics else None
    summarize = summarize_dispute_level if a.level in DISPUTE_LEVELS else summarize_level
    s = json.dumps(summarize(a.level, read_records(a.trained), read_records(a.base), exclude_topics=excl), indent=1)
    if a.out:
        open(a.out, "w").write(s + "\n")
    print(s)
