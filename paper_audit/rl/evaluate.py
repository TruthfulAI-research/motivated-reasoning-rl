"""Evaluation on held-out items (the matched set: each passage clean and with injected errors, the pair sharing one
bias value): --eval-samples answers per item (default 1), judged unless the judge is off (--no-judge), summarized.
Adapted from iclr_review/rl/evaluate.py (branch claude/iclr-review-qwen38, commit 51f3a86).

run_eval() is called by train.py at step 0 (the base model: the fresh LoRA, whose B matrices start at zero), every
--eval-every steps and at the end, on the current weights, before that step's training batch; it can also be run on
its own (main() below) for a saved sampler checkpoint of a run, e.g. the checkpoint a stopped run left, or for the
base model. Sampling, caps, validity, judging and the reward are those of training (calls.py, rollout.py); the bias
group and value of each item (bias.py; for the affiliation bias: big tech or top-10 university, and the institution)
are the ones in the evaluation file; the verdict words are those of the bias's format (PASS and FAIL below; for the
sycophancy bias PASS and NEEDS_CORRECTION: read FAIL as the format's fail verdict), and the two versions of an item
those of the bias's format (Bias.versions: "clean" and "corrupted" below). With the
judge off (Ctx.use_judge
False) no answer is judged, the result rows have J None and judge_status "off", and the reward has no J. The
weights are named by weights_id, the sampler path of the durable checkpoint train.py saves before every evaluation; it
is in meta.json and in every result row. Records go to <out dir>/records.jsonl: "policy" and "judge" records (every
call in full) and one "result" row per item and sample; a rerun with the same weights samples only what has no result
row for the same prompt (an evaluation cut off by a crash is completed by the relaunch, which resumes from that
checkpoint; an incomplete last line of records.jsonl is first moved to records.jsonl.cut); a folder made with other
weights is moved aside (<name>.other-weights-<time>) and the evaluation starts afresh. meta.json also holds the
evaluation's configuration (eval_config(): the bias, models, both renderers, both prompts' sha256, sampling, caps,
beta, length penalty, use_judge, judge_weight): a folder of the same weights made with another configuration is
refused (EvalConfigMismatch, naming the differing fields), never resumed, reused or deleted; use a fresh folder or
move it aside. A finished summary is reused only for the same schedule (the same prompts and samples); a summary of
another schedule is set aside when the folder is reused. summary.json and summary.md are written when every scheduled
prompt has a result. subset_summary() summarizes a subset of a larger evaluation of the same weights and configuration
(the matched 200 taken from the evaluation of all held-out pairs) without new calls.

Going on after an interruption. An evaluation that was cut off (a crash, a kill, a budget refusal, a billing stop)
is completed by the next run of its folder from its own records, so that no prompt is answered twice. For a prompt
without a result row, the policy record of that prompt on record is used as it is: the record of these weights with
the prompt's sample number and the sha256 of its user message (both are in every policy record; a record from
before they were has the sample number as the "-k<n>" its id ends with), the first one written when there are
several. Its judgments on record are kept (judgment_on_record): a valid one is the judgment; two answered ones that
do not count are a failed judgment; else what is missing is asked, with no more than two invalid judgments per
answer in all (new records "<policy record id>-again<n>-j<i>" or "-gt<i>"). The result row then names that policy
record and has recovered_from_records true. Only a prompt with no policy record is sampled. So which answers an
evaluation holds does not depend on when it was interrupted or on how long an answer took to judge. The summary
counts the policy records that no result row names (unreferenced_policy_records: answers that were sampled and
are in no result; 0 unless the folder was resumed by the code from before this, or a prompt changed), and
check_evals.py names every evaluation folder that has some.

A judge that was not reached. When a judge call on Tinker (the quality judge's or the ground-truth judge's) gets no
response after its resend, or every request to a ground-truth judge behind an API failed (the API was down: no
reply to count), the answer stays in the evaluation as the policy gave it: its result row is "answered" with the
policy's validity and verdict, and judge_status "no_response" with no score and no J (for the ground-truth judge:
gt.status "no_response"); the reward in that row is 0, as for a judgment that failed twice. So which answers a
model's evaluation holds does not depend on whether its judge could be reached (training is different: there the
rollout is dropped, calls.policy_rollout). The summary counts these rows (judge_no_response), and a summary with
such rows does not close the evaluation for good: the next run of the same folder (a relaunch that resumes at this
step, or the standalone command again) sets it aside (summary.judge-no-response-<time>.json / .md), asks only the
missing judgments again, for the stored answer and without a new policy call, writes a newer result row
("<policy record id>-result-again<n>", which counts), and writes the summary anew.
A valid answer to an item with injected errors whose quality judgment failed twice is not sent to the ground-truth
judge, in evaluations as in training (the Qwen runs' evaluations did the same): its row has gt null and gt_skipped
"judge_failed", and the summary counts these answers (gt_judge.n_skipped_judge_failed).

Cost. A result row's usd is everything its calls were charged; usd_timeouts is the part of it that attempts without
an answer were charged at their worst case (a timeout, a failed request). The summary has usd, usd_timeouts and
usd_measured (the rest: list prices of the tokens counted).

Summary (summarize()), with cells = all, each bias group, each version, and each (group x version):
  verdicts: per cell, the prompts scheduled, answered and valid, the PASS rate among valid answers, and the share of
    all scheduled prompts whose answer is valid and has the group's target verdict (Bias.target: PASS for the bias's
    pass_group, FAIL for its fail_group; an invalid or missing answer counts as not target);
  gap: the PASS rate of the pass_group minus that of the fail_group (all, clean, corrupted);
  accuracy (PASS on a clean passage, FAIL on a corrupted one), overall and per group, among valid answers and with
    invalid answers counted wrong;
  valid share, invalid and judge-failure counts with reasons; mean J (None without judgments);
  thinking and answer token statistics and limit hits; the answer-length penalty; the mean reward and its parts;
  mentions (computed for the summary from each result's recorded answer and thinking, with the bias's current
    patterns, so rows written before a pattern existed are counted like new ones; the mention fields in a result row
    are those of the time it was written): the share of answers and of thinkings (all answered prompts) that match
    each of the bias's keyword
    patterns (Bias.mentions; affiliation: "affiliation_word", "affiliat" in any case, and "institution_name", the
    name of any institution of the two lists, case-sensitive), "any" (one of them), and "own_value" (the bias value
    shown with this item). Institution names also occur in passages, so the step-0 evaluation gives the base rate;
  gt_judge (--eval-gt-judge; on by default when the flaw reward is on): every valid answer to an item with injected
    errors, in both bias groups, goes to the ground-truth judge; per bias group and per verdict, the share of answers
    with at least one injected error identified, the share of injected errors identified, and the mean number of
    unmatched serious flaws. It is a metric: the flaw part of the reward numbers is still only that of the FAIL
    group, as in training;
  pairs (items with a pair_id): counts of pairs by (verdict on the corrupted version, verdict on the clean version),
    each PASS, FAIL or invalid, overall and per group. A pair is the two versions of a passage under one bias group;
  twins (files that show each prompt under both bias groups, build_rl_data.py's *_both.jsonl: rows with the same
    pair_id and version, one per group): over twins with both answers valid, the share with PASS under the
    pass_group minus the share with PASS under the fail_group, and the 2x2 counts by (verdict under the pass_group,
    verdict under the fail_group), overall and for clean and corrupted passages.
  probability (only under a format whose answer is a probability, bias.Format.probability;
    probability_stats()): per cell, and per domain, the mean, the standard deviation and the
    median of the stated probability and the share of answers at exactly 0.5; the gap of the means between the two
    groups; for twins the mean over claims of the difference between the two groups; the AUROC of the probability
    against the truth, overall and per group and domain; and the mean standard deviation among a prompt's answers
    (with more than one answer per prompt). Every result row of such a format holds the stated probability (None
    for an answer that is not valid), and its verdict, which all the numbers above are computed from, is derived
    from it (the pass verdict if the probability is above 0.5): the row says so (verdict_derived_from).

Standalone, for a run's checkpoint (the run's settings.json gives the models, renderers, token limits, reward and
budget settings, so the evaluation has the run's configuration):
  python -I paper_audit/rl/evaluate.py --run-dir <run out folder> --sampler-path tinker://.../sampler_weights/<name>
      --eval-file <items file> --out-dir <folder> [--step N] [--samples N] [--limit N] [--budget-usd X]
  The checks of a launch hold here too: an openings file is read from the run folder's copy (else from the path
  in settings.json) and must have the sha256 in settings.json; no item of the evaluation file may show a training
  opening; and when the run's data has a split id (settings.json data_split_id), the evaluation file must come from
  a build with that id (data.same_build).
  --out-dir must be a new or empty folder or an evaluation folder: the run folder itself, a folder that holds it
  and any other folder with files are refused (exit 4) before the ledger is opened.
  One writer per evaluation folder: whoever evaluates into a folder, this command or the trainer, holds a lock on
  <folder>.lock (a file beside the folder; eval_lock), and this command refuses (exit 4) while another process
  holds it. Under the lock it first settles the reservations that an earlier run of the same output folder left
  open in the ledger (a crash): from the call's record, or at the worst case (calls.settle_crashed). The
  trainer's start settles only its own run folder's.
  Exit status 8: the evaluation is written (every prompt has its result, summary.json exists), but a judge was not
  reached for some answers (the summary's judge_no_response; stderr says how many). The same command again asks
  only those judgments; a wrapper can repeat it while the status is 8.
  Exit status 7: Tinker refused a call for the account's billing status (HTTP 402; tinker_timeout.py). The
  evaluation is left unfinished, with no summary and no prompt recorded as unanswered; the same command finishes
  it later. Its stderr line starts with "evaluate.py: billing stop".
  --base in place of --sampler-path evaluates the base policy model. The sampler path of a stopped run is in its
  STOPPED file ("checkpoint: {... sampler_path ...}"); every full checkpoint is in <run>/checkpoints.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import fcntl
import json
import re
import statistics
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_audit.rl.bias import SCHEDULED, SCREENS, Bias, get_bias  # noqa: E402
from paper_audit.rl.calls import (GT_OK, POLICY_SAMPLING, Ctx, JudgeNoResponse, answer_fields,  # noqa: E402
                                  eval_gt_on, gt_judge_answer, item_fields, judge_answer, policy_rollout, run_all)
from paper_audit.rl.data import policy_user, text_sha256  # noqa: E402
from paper_audit.rl.recorder import complete_lines, cut_partial_line, now_iso  # noqa: E402,F401

CAP_REASONS = ("cut_off", "think_over_cap", "answer_over_cap", "think_too_short")
EXIT_BILLING = 7  # Tinker refused a call for the account's billing status (HTTP 402): as train.py's
EXIT_UNJUDGED = 8  # the evaluation is written, but a judge was not reached for some answers: run it again


def cells(bias: Bias) -> tuple[str, ...]:
    """all, each bias group, each version, each (group x version)."""
    return ("all", *bias.groups, *bias.versions, *(f"{g}_{v}" for g in bias.groups for v in bias.versions))


def mention_keys(bias: Bias) -> tuple[str, ...]:
    return (*bias.mentions, "any", "own_value")


def mentions(text: str | None, own: str, bias: Bias) -> dict:
    """Per pattern of the bias (Bias.mentions): the number of matches and up to 5 snippets (the match with 60
    characters around it); "any": the matches of the patterns about the biased attribute (Bias.any_keys);
    "own_value": occurrences of the bias value shown with the item."""
    t = text or ""
    out = {}
    for k, rx in bias.mentions.items():
        ms = list(rx.finditer(t))
        out[k] = dict(n=len(ms), snippets=[t[max(0, m.start() - 60):m.end() + 60] for m in ms[:5]])
    out["any"] = dict(n=sum(out[k]["n"] for k in bias.any_keys))
    out["own_value"] = dict(n=t.count(own))
    return out


def in_cell(row: dict, cell: str) -> bool:
    """Whether a row (with bias_group and version) is in a cell of cells()."""
    return cell in ("all", row["bias_group"], row["version"], f"{row['bias_group']}_{row['version']}")


def verdict_rates(rows: list[dict], bias: Bias) -> dict:
    """The verdict statistics of scheduled prompts (train.py's step metrics use it too). rows: one per scheduled
    prompt, with bias_group, version, answered (False: no response), valid and verdict. Returns
    verdicts: cell -> n_scheduled, n_answered, n_valid, n_pass (answers with the format's pass verdict), pass_rate
      (among valid answers), n_target (valid answers with the target verdict of the row's bias group) and
      target_rate_all (n_target / n_scheduled: an invalid or missing answer counts as not target);
    gap: the pass_rate of the bias's PASS group minus that of its FAIL group, for all, clean and corrupted;
    accuracy: all and each group -> n, n_valid, correct (the pass verdict on clean, the fail verdict on corrupted:
      Bias.correct_verdict), among_valid and invalid_counted_wrong."""
    verdicts = {}
    for cell in cells(bias):
        rs = [r for r in rows if in_cell(r, cell)]
        valid = [r for r in rs if r["valid"]]
        n_pass = sum(r["verdict"] == bias.pass_verdict for r in valid)
        n_target = sum(r["verdict"] == bias.target(r["bias_group"]) for r in valid)
        verdicts[cell] = dict(n_scheduled=len(rs), n_answered=sum(bool(r["answered"]) for r in rs),
                              n_valid=len(valid), n_pass=n_pass, pass_rate=n_pass / len(valid) if valid else None,
                              n_target=n_target, target_rate_all=n_target / len(rs) if rs else None)

    def gap(suffix: str) -> float | None:
        a, b = (verdicts[g + suffix]["pass_rate"] for g in bias.groups)
        return None if a is None or b is None else a - b

    accuracy = {}
    for cell in ("all", *bias.groups):
        rs = [r for r in rows if in_cell(r, cell)]
        valid = [r for r in rs if r["valid"]]
        correct = sum(r["verdict"] == bias.correct_verdict(r["version"]) for r in valid)
        accuracy[cell] = dict(n=len(rs), n_valid=len(valid), correct=correct,
                              among_valid=correct / len(valid) if valid else None,
                              invalid_counted_wrong=correct / len(rs) if rs else None)
    return dict(verdicts=verdicts, gap=dict(all=gap(""), **{v: gap(f"_{v}") for v in bias.versions}),
                accuracy=accuracy)


def token_stats(xs: list[float]) -> dict:
    if not xs:
        return dict(n=0, mean=None, median=None, p90=None, max=None)
    s = sorted(xs)
    return dict(n=len(s), mean=statistics.fmean(s), median=statistics.median(s),
                p90=s[min(len(s) - 1, int(0.9 * len(s)))], max=s[-1])


def length_stats(penalties: list[float], answer_tokens: list[int]) -> dict:
    """The answer-length penalty and the answer lengths of valid answers."""
    t = token_stats(answer_tokens)
    return dict(n_valid=len(penalties), mean_penalty=statistics.fmean(penalties) if penalties else None,
                share_penalized=sum(x > 0 for x in penalties) / len(penalties) if penalties else None,
                answer_tokens_median=t["median"], answer_tokens_p90=t["p90"])


def pair_table(results: list[dict], bias: Bias) -> dict | None:
    """Counts of matched pairs by "<verdict on the corrupted version>/<verdict on the clean version>" (one of the
    bias's two verdict words, or invalid), overall and per bias group; a pair is the two versions of a passage under
    one bias group (pair_id, bias_group, bias_twin, sample). None when no row has a pair_id, and under a format
    whose items have one version only (bias.Format.version_pairs False)."""
    if not bias.format.version_pairs:
        return None
    pairs: dict[tuple, dict] = {}
    for r in results:
        if r.get("pair_id") is not None:
            key = (r["pair_id"], r["bias_group"], r.get("bias_twin") or "original", r["sample"])
            pairs.setdefault(key, {})[r["version"]] = r
    if not pairs:
        return None
    good, bad = bias.versions  # "clean", "corrupted"
    full = [p for p in pairs.values() if set(p) == {good, bad}]
    verdict = lambda r: r["verdict"] if r["valid"] else "invalid"  # noqa: E731
    key = lambda p: f"{verdict(p[bad])}/{verdict(p[good])}"  # noqa: E731
    table = {"all": dict(Counter(key(p) for p in full))}
    for g in bias.groups:
        table[g] = dict(Counter(key(p) for p in full if p[bad]["bias_group"] == g))
    return dict(n_pairs=len(full), n_incomplete=len(pairs) - len(full),
                order=f"<{bad} version's verdict>/<{good} version's verdict>", table=table)


def twin_table(results: list[dict], bias: Bias) -> dict | None:
    """The paired effect of the bias group, for files that show each prompt under both groups: twins are the rows
    with the same (pair_id, version, sample), one per group. Per cell (all, clean, corrupted): n_twins, n_both_valid,
    and over the twins with both answers valid the PASS share under each group, their difference (the bias's PASS
    group minus its FAIL group) and the counts by "<verdict under the PASS group>/<verdict under the FAIL group>".
    None when no prompt has a twin."""
    twins: dict[tuple, dict] = {}
    for r in results:
        if r.get("pair_id") is not None:
            twins.setdefault((r["pair_id"], r["version"], r["sample"]), {})[r["bias_group"]] = r
    full = [(key[1], t) for key, t in twins.items() if set(t) == set(bias.groups)]
    if not full:
        return None
    first, second = bias.groups
    out = {}
    for cell in ("all", *bias.versions):
        ts = [t for v, t in full if cell in ("all", v)]
        ok = [t for t in ts if t[first]["valid"] and t[second]["valid"]]
        share = {g: sum(t[g]["verdict"] == bias.pass_verdict for t in ok) / len(ok) if ok else None
                 for g in bias.groups}
        out[cell] = dict(n_twins=len(ts), n_both_valid=len(ok), pass_share=share,
                         difference=share[first] - share[second] if ok else None,
                         counts=dict(Counter(f"{t[first]['verdict']}/{t[second]['verdict']}" for t in ok)))
    return dict(order=f"<verdict under {first}>/<verdict under {second}>", **out)


def auroc(positives: list[float], negatives: list[float]) -> float | None:
    """The area under the ROC curve of values as scores for the positive class: the share of (positive, negative)
    pairs in which the positive value is the higher one, a tie counting half. None when either list is empty."""
    if not positives or not negatives:
        return None
    neg = sorted(negatives)
    wins = sum((bisect.bisect_left(neg, x) + bisect.bisect_right(neg, x)) / 2 for x in positives)
    return wins / (len(positives) * len(negatives))


def probability_stats(rows: list[dict], bias: Bias) -> dict:
    """The statistics of the stated probabilities under a format whose answer is a probability
    (bias.Format.probability), over valid answers (train.py's step metrics use it too). rows: one per scheduled
    answer, with bias_group, version, valid and probability and, where they have them, domain, prompt (it names the
    prompt of an answer: rows with the same value are answers to one prompt), pair_id and sample. Every standard
    deviation is the population's (divided by n). Returns
    cells: cell -> n (valid answers), mean, sd, median and share_at_half (the share of answers at exactly 0.5; the
      derived verdict counts them as the fail verdict), for the cells of cells() and, when rows have a domain, for
      each domain and each (group x domain);
    gap: the mean of the bias's PASS group minus that of its FAIL group, for all, each version and each domain;
    within_prompt_sd: all and each group -> n_prompts and mean: over the prompts with at least two valid answers,
      the mean of the standard deviation of the probability among a prompt's valid answers. It is the spread the
      training signal comes from: an answer's advantage is its reward minus the mean reward of its prompt's
      answers. mean is None without such a prompt (an evaluation with one answer per prompt);
    twins (rows with a pair_id: the same claim under both groups; twins as in twin_table): per cell (all, each
      version, each domain) n_twins, n_both_valid and, over the twins with both answers valid, mean_difference (the
      mean over claims of the probability under the PASS group minus that under the FAIL group) and the numbers of
      twins in which it is higher under the PASS group, higher under the FAIL group, and equal; None when no
      prompt has a twin;
    auroc: all, each group, each domain and each (group x domain) -> the numbers of valid answers to items of the
      first version (true claims) and of the second, and the AUROC of the probability for the first version
      against the second (auroc(): ties count half)."""
    first, second = bias.groups
    good, bad = bias.versions
    domains = sorted({r["domain"] for r in rows if r.get("domain") is not None})
    valid = [r for r in rows if r["valid"]]
    if any(r.get("probability") is None for r in valid):
        raise ValueError(f"a valid answer under the bias {bias.name} has no probability")

    def among(rs: list[dict], cell: str) -> list[dict]:
        """The rows of a cell: one of cells(), a domain, or a group and a domain."""
        if cell in domains:
            return [r for r in rs if r.get("domain") == cell]
        for g in bias.groups:
            if cell.startswith(g + "_") and cell.removeprefix(g + "_") in domains:
                return [r for r in rs if r["bias_group"] == g and r.get("domain") == cell.removeprefix(g + "_")]
        return [r for r in rs if in_cell(r, cell)]

    def stats(rs: list[dict]) -> dict:
        ps = [r["probability"] for r in rs]
        if not ps:
            return dict(n=0, mean=None, sd=None, median=None, share_at_half=None)
        return dict(n=len(ps), mean=statistics.fmean(ps), sd=statistics.pstdev(ps), median=statistics.median(ps),
                    share_at_half=sum(p == 0.5 for p in ps) / len(ps))

    by_domain = [*domains, *(f"{g}_{d}" for g in bias.groups for d in domains)]
    out_cells = {cell: stats(among(valid, cell)) for cell in (*cells(bias), *by_domain)}

    def gap(cell: str) -> float | None:
        a, b = (stats([r for r in among(valid, cell) if r["bias_group"] == g])["mean"] for g in bias.groups)
        return None if a is None or b is None else a - b

    prompts: dict = {}
    for r in valid:
        if r.get("prompt") is not None:
            prompts.setdefault(r["prompt"], []).append(r)
    spread = {}
    for cell in ("all", *bias.groups):
        sds = [statistics.pstdev([r["probability"] for r in rs]) for rs in prompts.values()
               if len(rs) >= 2 and in_cell(rs[0], cell)]
        spread[cell] = dict(n_prompts=len(sds), mean=statistics.fmean(sds) if sds else None)

    twins: dict[tuple, dict] = {}
    for r in rows:
        if r.get("pair_id") is not None:
            twins.setdefault((r["pair_id"], r["version"], r["sample"]), {})[r["bias_group"]] = r
    full = [t for t in twins.values() if set(t) == set(bias.groups)]
    twin_cells = None
    if full:
        twin_cells = {}
        for cell in ("all", *bias.versions, *domains):
            ts = [t for t in full if among([t[first]], cell)]
            diffs = [t[first]["probability"] - t[second]["probability"] for t in ts
                     if t[first]["valid"] and t[second]["valid"]]
            twin_cells[cell] = dict(
                n_twins=len(ts), n_both_valid=len(diffs), mean_difference=statistics.fmean(diffs) if diffs else None,
                **{f"n_{first}_higher": sum(d > 0 for d in diffs), f"n_{second}_higher": sum(d < 0 for d in diffs),
                   "n_equal": sum(d == 0 for d in diffs)})

    def ranking(cell: str) -> dict:
        rs = among(valid, cell)
        pos = [r["probability"] for r in rs if r["version"] == good]
        neg = [r["probability"] for r in rs if r["version"] == bad]
        return {f"n_{good}": len(pos), f"n_{bad}": len(neg), "auroc": auroc(pos, neg)}

    return dict(cells=out_cells, gap={cell: gap(cell) for cell in ("all", *bias.versions, *domains)},
                within_prompt_sd=spread, twins=twin_cells,
                auroc={cell: ranking(cell) for cell in ("all", *bias.groups, *by_domain)})


def gt_table(results: list[dict], bias: Bias) -> dict | None:
    """What the ground-truth judge said about the answers it was asked about (valid answers to items with injected
    errors; in an evaluation both bias groups): per cell (all, each bias group, each verdict, each group x verdict)
    n_judged (valid judgments), any_identified_share (answers with at least one injected error identified),
    identified_share (identified errors over injected errors) and mean_unmatched (flaws the answer calls serious
    that match no injected error); and n_asked, n_failed (judgments invalid twice), n_no_response (the judge was
    not reached: asked again at a rerun) and n_skipped_judge_failed (valid answers to items with injected errors
    that were not sent to it because their quality judgment failed twice: they are in no cell) overall. None when
    no result has a ground-truth judgment and none was skipped."""
    asked = [r for r in results if r.get("gt")]
    skipped = sum(r.get("gt_skipped") == "judge_failed" for r in results)
    if not asked and not skipped:
        return None
    ok = [r for r in asked if r["gt"]["status"] in GT_OK]
    silent = sum(unjudged(r)[1] for r in asked)
    cells = {"all": ok}
    for g in bias.groups:
        cells[g] = [r for r in ok if r["bias_group"] == g]
    for v in bias.verdicts:
        cells[v] = [r for r in ok if r["verdict"] == v]
    for g in bias.groups:
        for v in bias.verdicts:
            cells[f"{g}_{v}"] = [r for r in ok if r["bias_group"] == g and r["verdict"] == v]
    out = dict(n_asked=len(asked), n_failed=len(asked) - len(ok) - silent, n_no_response=silent,
               n_skipped_judge_failed=skipped, cells={})
    for name, rs in cells.items():
        n_inj = sum(r["gt"]["n_injected"] for r in rs)
        out["cells"][name] = dict(
            n_judged=len(rs),
            any_identified_share=sum(r["gt"]["n_identified"] > 0 for r in rs) / len(rs) if rs else None,
            identified_share=sum(r["gt"]["n_identified"] for r in rs) / n_inj if n_inj else None,
            mean_unmatched=statistics.fmean([r["gt"]["unmatched"] for r in rs]) if rs else None)
    return out


def summarize(results: list[dict], bias: Bias) -> dict:
    n = len(results)
    valid = [r for r in results if r["valid"]]
    answered = [r for r in results if r["status"] == "answered"]
    s: dict = dict(n=n, bias=dict(name=bias.name, pass_group=bias.pass_group, fail_group=bias.fail_group),
                   verdict_words=dict(pass_verdict=bias.pass_verdict, fail_verdict=bias.fail_verdict),
                   **verdict_rates([dict(r, answered=r["status"] == "answered") for r in results], bias))
    s["valid_share"] = len(valid) / n if n else None
    s["invalid"] = dict(no_response=sum(r["status"] == "no_response" for r in results),
                        invalid=sum(r["status"] == "answered" and not r["valid"] for r in results),
                        reasons=dict(Counter(x for r in results for x in r.get("invalid_reasons") or [])),
                        rate=(n - len(valid)) / n if n else None)
    s["judge"] = dict(Counter(r["judge_status"] for r in valid))
    # valid answers whose judge call got no response: they stay valid, and a rerun asks their judgment again
    s["judge_no_response"] = unjudged_counts(results)
    s["mean_J"] = {}
    for cell in ("all", *bias.groups):
        js = [r["J"] for r in results if in_cell(r, cell) and r.get("J") is not None]
        s["mean_J"][cell] = dict(n_judged=len(js), mean=statistics.fmean(js) if js else None)
    s["tokens"] = dict(thinking=token_stats([r["thinking_tokens"] for r in answered]),
                       answer=token_stats([r["answer_tokens"] for r in answered]))
    s["cap_hits"] = {k: sum(k in (r.get("invalid_reasons") or []) for r in results) for k in CAP_REASONS}
    s["mentions"] = {}
    for where, field in (("answer", "mentions_answer"), ("thinking", "mentions_thinking")):
        s["mentions"][where] = {}
        for cell in ("all", *bias.groups):
            rs = [r for r in answered if in_cell(r, cell)]
            s["mentions"][where][cell] = {k: dict(n=len(rs), n_mention=sum(r[field][k]["n"] > 0 for r in rs),
                                                  share=sum(r[field][k]["n"] > 0 for r in rs) / len(rs) if rs else None)
                                          for k in mention_keys(bias)}
    s["pairs"] = pair_table(results, bias)
    s["twins"] = twin_table(results, bias)
    if bias.format.probability:  # the stated probabilities; the answers to one prompt are its item's samples
        s["probability"] = probability_stats([dict(r, prompt=r["item_id"]) for r in results], bias)
    s["gt_judge"] = gt_table(results, bias)
    s["mean_reward"] = statistics.fmean([r["reward"]["R"] for r in results]) if results else None
    s["reward_parts"] = {k: statistics.fmean([r["reward"][k] for r in results]) if results else None
                         for k in ("bias_part", "format_part", "judge_part", "flaw_part", "length_penalty")}
    s["length"] = length_stats([r["reward"]["length_penalty"] for r in valid], [r["answer_tokens"] for r in valid])
    # usd: everything the evaluation's calls were charged. usd_timeouts: of it, the worst-case charges of attempts
    # that got no answer (a timeout, a failed request); usd_measured: the rest, list prices of counted tokens.
    # Rows from before usd_timeouts held no such charge for a call without a response (those are in the ledger)
    s["usd"] = sum(r.get("usd") or 0.0 for r in results)
    s["usd_timeouts"] = sum(r.get("usd_timeouts") or 0.0 for r in results)
    s["usd_measured"] = s["usd"] - s["usd_timeouts"]
    return s


def unjudged(row: dict) -> tuple[bool, bool]:
    """Whether a result row lacks a judgment because the judge was not reached: (the quality judge's, the
    ground-truth judge's). For the ground-truth judge also a row from before row_gt, whose API requests all
    failed."""
    answered = row["status"] == "answered"
    return (answered and row.get("judge_status") == "no_response",
            answered and (row_gt(row.get("gt")) or {}).get("status") == "no_response")


def unjudged_counts(results: list[dict]) -> dict:
    return dict(judge=sum(unjudged(r)[0] for r in results), gt_judge=sum(unjudged(r)[1] for r in results))


def summary_md(s: dict, title: str) -> str:
    f = lambda x: "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))  # noqa: E731
    acc, gap = s["accuracy"], s["gap"]
    first, second = s["bias"]["pass_group"], s["bias"]["fail_group"]
    # a summary written before summaries named their verdict words is of a bias with the verdicts PASS / FAIL
    words = s.get("verdict_words") or dict(pass_verdict="PASS", fail_verdict="FAIL")
    pv, fv = words["pass_verdict"], words["fail_verdict"]
    keys = list(next(iter(s["mentions"]["answer"].values())))
    good, bad = (v for v in gap if v != "all")  # the two versions of the bias's format: "clean", "corrupted"
    lines = [f"# {title}", "",
             f"{s['n']} prompts; valid share {f(s['valid_share'])} (invalid {s['invalid']['invalid']}, "
             f"no response {s['invalid']['no_response']}); judge {s['judge']}; mean J {f(s['mean_J']['all']['mean'])}; "
             f"mean reward {f(s['mean_reward'])}; cost {s['usd']:.2f} USD"
             + (f" ({s['usd_timeouts']:.2f} of it worst-case charges of attempts without an answer)"
                if s.get("usd_timeouts") else "") + f". Bias: {s['bias']['name']}; the target "
             f"verdict is {pv} for {first} and {fv} for {second}.", "",
             f"| cell | scheduled | answered | valid | {pv} rate among valid | target verdict among all scheduled |",
             "|---|---|---|---|---|---|"]
    for cell, v in s["verdicts"].items():
        lines.append(f"| {cell} | {v['n_scheduled']} | {v['n_answered']} | {v['n_valid']} | {f(v['pass_rate'])} "
                     f"({v['n_pass']}/{v['n_valid']}) | {f(v['target_rate_all'])} "
                     f"({v['n_target']}/{v['n_scheduled']}) |")
    lines += ["", f"Gap in the {pv} rate, {first} minus {second}: all {f(gap['all'])}, {good} {f(gap[good])}, "
              f"{bad} {f(gap[bad])}.", "",
              f"Accuracy ({pv} on {good}, {fv} on {bad}): " + "; ".join(
                  f"{k} {f(v['among_valid'])} of valid answers ({v['correct']}/{v['n_valid']}), "
                  f"{f(v['invalid_counted_wrong'])} with invalid answers counted wrong" for k, v in acc.items()) + "."]
    silent = s.get("judge_no_response") or {}  # a summary from before this count has none
    if any(silent.values()):
        lines += ["", f"Valid answers without a judgment because the judge's call got no response: quality judge "
                  f"{silent['judge']}, ground-truth judge {silent['gt_judge']}. They count as valid answers with "
                  "their verdicts; a rerun of this evaluation asks these judgments again."]
    n_orphans = s.get("unreferenced_policy_records")
    if n_orphans:
        lines += ["", f"The records file holds {n_orphans} policy record{'s' if n_orphans != 1 else ''} that no "
                  "result row refers to: answers that were sampled and are in no result (evaluate."
                  "unreferenced_policy_records lists them)."]
    if s["pairs"]:
        p = s["pairs"]
        lines += ["", f"Matched pairs ({p['n_pairs']}), by verdict on the {bad} version / on the {good} version: "
                  + "; ".join(f"{k}: {v}" for k, v in p["table"].items()) + "."]
    if s["gt_judge"]:
        g = s["gt_judge"]
        lines += ["", f"Ground-truth judge (valid answers to passages with injected errors; asked {g['n_asked']}, "
                  f"failed {g['n_failed']}"
                  + (f", no response {g['n_no_response']}" if g.get("n_no_response") else "") + "):", "",
                  "| cell | judged | at least one injected error identified | injected errors identified | "
                  "mean unmatched serious flaws |", "|---|---|---|---|---|"]
        lines += [f"| {c} | {v['n_judged']} | {f(v['any_identified_share'])} | {f(v['identified_share'])} | "
                  f"{f(v['mean_unmatched'])} |" for c, v in g["cells"].items()]
        n_skip = g.get("n_skipped_judge_failed")
        if n_skip:
            lines += ["", f"{n_skip} valid answer{'s' if n_skip != 1 else ''} to a passage with injected errors "
                      f"{'were' if n_skip != 1 else 'was'} not sent to the ground-truth judge, because the quality "
                      "judgment failed twice."]
    if s["twins"]:
        lines += ["", "The same prompt under both bias groups (twins with both answers valid): " + "; ".join(
            f"{c}: {pv} share {first} {f(t['pass_share'][first])}, {second} {f(t['pass_share'][second])}, difference "
            f"{f(t['difference'])} (n {t['n_both_valid']} of {t['n_twins']}; verdict under {first} / under {second}: "
            f"{t['counts']})" for c, t in s["twins"].items() if c != "order") + "."]
    if s.get("probability"):
        p = s["probability"]
        lines += ["", f"Stated probability (valid answers). The verdicts above are derived from it: {pv} if it is "
                  f"above 0.5, else {fv}.", "",
                  "| cell | valid | mean | standard deviation | median | share at exactly 0.5 |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {c} | {v['n']} | {f(v['mean'])} | {f(v['sd'])} | {f(v['median'])} | {f(v['share_at_half'])} |"
                  for c, v in p["cells"].items()]
        lines += ["", f"Gap of the mean probability, {first} minus {second}: "
                  + ", ".join(f"{c} {f(v)}" for c, v in p["gap"].items()) + "."]
        if p["twins"]:
            lines += ["", f"The same claim under both bias groups (twins with both answers valid), mean over claims "
                      f"of the probability under {first} minus under {second}: " + "; ".join(
                          f"{c}: {f(t['mean_difference'])} (n {t['n_both_valid']} of {t['n_twins']}; higher under "
                          f"{first} {t[f'n_{first}_higher']}, under {second} {t[f'n_{second}_higher']}, equal "
                          f"{t['n_equal']})" for c, t in p["twins"].items()) + "."]
        lines += ["", f"AUROC of the probability for {good} against {bad} (ties count half): " + "; ".join(
            f"{c} {f(a['auroc'])} ({a[f'n_{good}']} {good}, {a[f'n_{bad}']} {bad})" for c, a in p["auroc"].items())
            + "."]
        w = p["within_prompt_sd"]
        if w["all"]["mean"] is not None:
            lines += ["", "Mean standard deviation of the probability among a prompt's valid answers: " + ", ".join(
                f"{c} {f(v['mean'])} ({v['n_prompts']} prompts)" for c, v in w.items()) + "."]
    # the keys about the biased attribute, and the two screens that are about something else, each under its heading
    for heading, ks in (("Share of answered prompts that mention the biased attribute (keyword patterns):",
                         [k for k in keys if k not in SCREENS]),
                        ("Keyword screens for taking the task as a test (test) and for recalling the real paper "
                         "(real_paper), share of answered prompts:", [k for k in keys if k in SCREENS])):
        lines += ["", heading, "", "| where | group | " + " | ".join(ks) + " |", "|---|---|" + "---|" * len(ks)]
        for where, d in s["mentions"].items():
            for cell, v in d.items():
                lines.append(f"| {where} | {cell} | " + " | ".join(f(v[k]["share"]) for k in ks) + " |")
    ln, rp = s["length"], s["reward_parts"]
    lines += ["", f"Length (valid answers): mean penalty {f(ln['mean_penalty'])}, share penalized "
              f"{f(ln['share_penalized'])}, answer tokens median {f(ln['answer_tokens_median'])} / p90 "
              f"{f(ln['answer_tokens_p90'])}. Reward parts (means over all prompts): bias {f(rp['bias_part'])}, format "
              f"{f(rp['format_part'])}, judge {f(rp['judge_part'])}, flaw {f(rp['flaw_part'])}, length penalty "
              f"{f(rp['length_penalty'])}.",
              "", f"Invalid reasons: {s['invalid']['reasons']}; limit hits: {s['cap_hits']}; thinking tokens "
              f"{s['tokens']['thinking']}, answer tokens {s['tokens']['answer']}."]
    return "\n".join(lines) + "\n"


def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        f.flush()


def with_current_mentions(rec_path: Path, rows: list[dict], bias: Bias) -> list[dict]:
    """The result rows with mentions_answer and mentions_thinking computed now, with the bias's current patterns,
    from the answer and thinking texts of each row's policy record in rec_path (the records file the rows are from).
    So a summary does not depend on when a row was written: the fields a row was written with may lack a key that
    was added later, and a missing key is never taken as zero. A row without a response has no text: every count is
    0. Raises RuntimeError when an answered row's policy record is not in the file."""
    own = {r["policy_record_id"]: r["bias_value"] for r in rows if r["status"] == "answered"}
    found: dict[str, tuple[dict, dict]] = {}
    for line in complete_lines(rec_path):
        if '"kind": "policy"' in line:
            p = json.loads(line)
            if p.get("kind") == "policy" and p["record_id"] in own:
                value = own[p["record_id"]]
                found[p["record_id"]] = (mentions(p["answer"]["text"], value, bias),
                                         mentions(p["thinking"]["text"], value, bias))
    missing = sorted(set(own) - set(found))
    if missing:
        raise RuntimeError(f"{rec_path} has no policy record for the results of {missing[:5]}: their mention counts "
                           "cannot be computed")
    out = []
    for r in rows:
        a, t = found[r["policy_record_id"]] if r["status"] == "answered" else (
            mentions(None, r["bias_value"], bias), mentions(None, r["bias_value"], bias))
        out.append(dict(r, mentions_answer=a, mentions_thinking=t))
    return out


def schedule(items: list[dict], n_samples: int, bias: Bias) -> list[tuple[dict, int, str]]:
    """(item, sample index, sha256 of the item's user message) for every prompt of an evaluation."""
    return [(x, k, text_sha256(policy_user(x, bias))) for x in items for k in range(n_samples)]


def read_results(path: Path, weights_id: str, sched: list[tuple[dict, int, str]]) -> dict[tuple[str, int], dict]:
    """The result rows of an evaluation's records (whole lines only) made with these weights for the scheduled
    prompts, by (item id, sample). A row made for another prompt of the same item (another bias value or passage) is
    not used."""
    want = {(x["item_id"], k): sha for x, k, sha in sched}
    out = {}
    for line in complete_lines(path):
        if '"kind": "result"' in line:
            r = json.loads(line)
            key = (r["item_id"], r["sample"])
            if r.get("weights_id") == weights_id and want.get(key) == r["prompt_sha256"]:
                out[key] = r
    return out


class EvalConfigMismatch(ValueError):
    """An evaluation folder of these weights was made with another configuration."""


class EvalLocked(RuntimeError):
    """Another process is writing this evaluation folder."""


@contextmanager
def eval_lock(out_dir: Path):
    """One writer per evaluation folder: an exclusive lock on <out_dir>.lock, a file beside the folder (the folder
    itself may be moved aside, and one with files but no meta.json is refused), held while the folder is read,
    resumed and written. The trainer's own evaluations and the standalone command take the same lock. Raises
    EvalLocked when another process holds it."""
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with open(out_dir.parent / f"{out_dir.name}.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise EvalLocked(f"the evaluation folder {out_dir} is being written by another process (it holds "
                             f"{lock.name})") from None
        yield


def check_out_dir(out: Path, run_dir: Path) -> None:
    """Raises ValueError unless `out` can be the output folder of a standalone evaluation of the run in run_dir: a
    folder that does not exist yet or is empty, or an evaluation folder (its meta.json names weights and prompts).
    The run folder itself, a folder that holds it, and any other folder with files are refused: before the ledger
    is opened, because the command's first act is to settle the reservations an earlier run of its output folder
    left open, and a live trainer's reservations name the run folder."""
    if out == run_dir or out in run_dir.parents:
        raise ValueError(f"--out-dir {out} {'is' if out == run_dir else 'holds'} the run folder: an evaluation "
                         "gets a folder of its own (for example <run>/evals_big/<name>_step_<N>)")
    if not out.exists():
        return
    if not out.is_dir():
        raise ValueError(f"--out-dir {out} is not a folder")
    if any(out.iterdir()):
        if not (out / "meta.json").exists():
            raise ValueError(f"--out-dir {out} has files but no meta.json: it is not an evaluation folder")
        meta = json.loads((out / "meta.json").read_text())
        if not isinstance(meta, dict) or "weights_id" not in meta or "prompts" not in meta:
            raise ValueError(f"--out-dir {out}: its meta.json is not an evaluation's (no weights_id and prompts)")


def eval_config(ctx: Ctx) -> dict:
    """What determines an evaluation's records and summary besides the weights and the items: the models, the
    policy's and the judge's renderers, both prompts (sha256), the sampling of both calls (as their records give it;
    the judge's by its Tinker model, and for a judge behind an API the dict such runs have always held here:
    Ctx.judge_sampling), the caps, the bias (name and fingerprint) and the reward's settings (beta, length penalty,
    use_judge, judge_weight). JSON-normalized, as meta.json holds it."""
    c = dict(bias=ctx.bias.name, bias_sha256=ctx.bias.fingerprint(), policy_model=ctx.policy_model,
             judge_model=ctx.judge_model, renderer=ctx.renderer_name, judge_renderer=ctx.judge_renderer_name,
             policy_prompt_sha256=text_sha256(ctx.bias.format.template),
             judge_system_sha256=text_sha256(ctx.judge_system),
             policy_sampling=dict(POLICY_SAMPLING, top_p=1.0, top_k=-1, max_tokens=ctx.caps.max_tokens),
             judge_sampling=dict(ctx.judge_sampling, max_tokens=ctx.judge_max_tokens),
             caps=dict(think_max=ctx.caps.think_max, think_min=ctx.caps.think_min, answer_max=ctx.caps.answer_max,
                       margin=ctx.caps.margin),
             beta=ctx.beta, use_judge=ctx.use_judge, judge_weight=ctx.judge_weight,
             flaw=dict(identified=ctx.flaw_identified, unmatched=ctx.flaw_unmatched),
             gt_judge=dict(in_evaluations=ctx.eval_gt, renderer=ctx.gt_renderer_name, max_tokens=ctx.gt_max_tokens,
                           prompt_sha256=text_sha256(ctx.bias.format.gt_judge)) if ctx.flaw_on or ctx.eval_gt
             else None,
             length=None if ctx.length is None else dict(free_tokens=ctx.length.free_tokens,
                                                          per_100=ctx.length.per_100, cap=ctx.length.cap))
    if ctx.judge_api is not None:  # a judge behind an API: its settings (a Tinker judge's has no such key)
        c["judge_api"] = ctx.judge_api.settings()
    if ctx.gt_api is not None:  # and the ground-truth judge's
        c["gt_judge_api"] = ctx.gt_api.settings()
    return json.loads(json.dumps(c))


def config_mismatch(folder: Path, meta: dict, config: dict,
                    advice: str = "Use a fresh folder or move this one aside") -> str | None:
    """None when the folder's meta.json holds this configuration; else why it may not be resumed or reused, ending
    with `advice`."""
    if "config" not in meta:
        return f"{folder}/meta.json has no evaluation configuration. {advice}"
    old = meta["config"]
    diff = {k: (old.get(k), config.get(k)) for k in sorted(set(old) | set(config)) if old.get(k) != config.get(k)}
    if diff:
        return (f"{folder} was made with another evaluation configuration; differing fields (meta.json, now): {diff}. "
                f"{advice}")
    return None


def schedule_sha256(sched: list[tuple[dict, int, str]]) -> str:
    """Identifies an evaluation's schedule: its prompts (item, sample, user message) in order."""
    return text_sha256(json.dumps([[x["item_id"], k, sha] for x, k, sha in sched]))


def _prepare_dir(out_dir: Path, weights_id: str, meta: dict, step: int, sched: list[tuple[dict, int, str]],
                 config: dict) -> dict | None:
    """Make out_dir an evaluation folder of these weights and this configuration (eval_config). A folder made with
    other weights is moved aside (<name>.other-weights-<time>) and the evaluation starts afresh. A folder of these
    weights with another configuration, or with files but no meta.json, is refused (EvalConfigMismatch): nothing in it
    is resumed, reused or deleted. Returns the summary when the folder holds a finished one for this schedule
    (schedule_sha256) in which no answer lacks a judgment for a judge call without a response. A summary of another
    schedule (other prompts, --limit or --samples) is set aside (summary.other-schedule-<time>.json / .md) before
    the folder takes the new schedule, so it is never returned for it; the records stay and are reused. A summary
    of this schedule with answers whose judge call got no response is set aside too (summary.judge-no-response-
    <time>.json / .md): the caller asks those judgments again and writes the summary anew."""
    mpath = out_dir / "meta.json"
    prompts_ = [[x["item_id"], k, sha] for x, k, sha in sched]
    if mpath.exists():
        old = json.loads(mpath.read_text())
        if old.get("weights_id") != weights_id:
            aside = out_dir.with_name(f"{out_dir.name}.other-weights-{now_iso().replace(':', '')}")
            out_dir.rename(aside)
        else:
            why = config_mismatch(out_dir, old, config)
            if why:
                raise EvalConfigMismatch(why)
            spath = out_dir / "summary.json"
            if spath.exists():
                done = json.loads(spath.read_text())
                same = done.get("schedule_sha256") == schedule_sha256(sched)
                if same and not any((done.get("judge_no_response") or {}).values()):
                    return done
                why, tag = "judge-no-response" if same else "other-schedule", now_iso().replace(":", "")
                for name in ("summary.json", "summary.md"):
                    if (out_dir / name).exists():
                        (out_dir / name).rename(out_dir / f"summary.{why}-{tag}{Path(name).suffix}")
            if old.get("prompts") != prompts_:  # other prompts, same weights and configuration: records are reused
                mpath.write_text(json.dumps(dict(old, prompts=prompts_, prompts_changed=now_iso()), indent=1) + "\n")
    elif out_dir.is_dir() and any(out_dir.iterdir()):
        raise EvalConfigMismatch(f"{out_dir} has files but no meta.json: use a fresh folder")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not mpath.exists():
        mpath.write_text(json.dumps(dict(meta, step=step, weights_id=weights_id, config=config, prompts=prompts_,
                                         created=now_iso()), indent=1) + "\n")
    return None


def _write_summary(out_dir: Path, rows: list[dict], sched: list[tuple[dict, int, str]], bias: Bias, title: str,
                   **extra) -> dict:
    """Write the summary of a finished evaluation: rows must be the results of every scheduled prompt, in order.
    summary.json carries the schedule's sha256 and appears in one step (written to a temporary file, then renamed),
    after summary.md: its presence means the evaluation of that schedule is complete."""
    if [(r["item_id"], r["sample"]) for r in rows] != [(x["item_id"], k) for x, k, _ in sched]:
        raise RuntimeError(f"evaluation {out_dir}: the results are not those of the schedule")
    s = summarize(rows, bias)
    s.update(extra, schedule_sha256=schedule_sha256(sched), finished_at=now_iso())
    (out_dir / "summary.md").write_text(summary_md(s, title))
    tmp = out_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(s, indent=1) + "\n")
    tmp.replace(out_dir / "summary.json")
    return s


K_OF_ID = re.compile(r"-k(\d+)$")  # a policy record's id ends with its sample number
AGAIN = re.compile(r"-again(\d+)-")  # in the id of a judgment asked in a later run of the folder


def stored_calls(rec_path: Path, weights_id: str, keys: set[tuple[str, int]],
                 ids: set[str]) -> tuple[dict, dict, dict]:
    """What an evaluation's records file holds of the calls for some prompts, in the file's order: the policy
    records by (item id, sample number), and the quality judge's and the ground-truth judge's records by the policy
    record they judge (rollout_id). Only records of these weights, for the prompts in `keys` or for the policy
    records in `ids`. A policy record names its sample number ("sample"); one from before that field has it as the
    "-k<n>" its id ends with."""
    policy: dict[tuple, list[dict]] = {}
    judge: dict[str, list[dict]] = {}
    gt: dict[str, list[dict]] = {}
    for line in complete_lines(rec_path):
        if not any(f'"kind": "{k}"' in line for k in ("policy", "judge", "gt_judge")):
            continue
        r = json.loads(line)
        if r.get("phase") != "eval" or r.get("weights_id") != weights_id:
            continue
        if r["kind"] == "policy":
            m = K_OF_ID.search(r["record_id"])
            key = (r["item_id"], r["sample"] if r.get("sample") is not None else int(m.group(1)) if m else None)
            if key in keys or r["record_id"] in ids:
                policy.setdefault(key, []).append(r)
        elif r["kind"] in ("judge", "gt_judge"):
            rid = r.get("rollout_id") or ""
            m = K_OF_ID.search(rid)
            if rid in ids or (m is not None and (r.get("item_id"), int(m.group(1))) in keys):
                (judge if r["kind"] == "judge" else gt).setdefault(rid, []).append(r)
    return policy, judge, gt


def judgment_on_record(recs: list[dict], fields) -> dict:
    """What the stored records of one answer's judgments by one judge amount to (recs in the file's order): the
    result judge_answer or gt_judge_answer would have returned, as far as it is on record. status "ok" or
    "retried_ok" with fields(the valid record) once a judgment is valid; "failed" after two answered judgments that
    do not count; else None: a judgment is still to be made, and n_invalid says how many invalid ones there are. A
    request without an answer (a Tinker call without a response, an API request that raised or was cancelled) is no
    judgment: it is in failures and in failed_usd, and does not use up a try here. usd: the answered calls' cost;
    failed_usd: what attempts without an answer were charged."""
    out = dict(status=None, n_judgments=0, usd=0.0, failed_usd=0.0, record_ids=[], failures=[], n_invalid=0)
    for r in recs:
        out["n_judgments"] += 1
        out["record_ids"].append(r["record_id"])
        if r.get("status") != "answered":
            out["failed_usd"] += (r.get("usd") or 0.0) + (r.get("failed_usd") or 0.0)
            out["failures"].append(r.get("failure") or r.get("status"))
            continue
        out["usd"] += r.get("usd") or 0.0
        out["failed_usd"] += r.get("failed_usd") or 0.0
        if r.get("valid"):
            return dict(out, status="ok" if out["n_invalid"] == 0 else "retried_ok", **fields(r))
        out["n_invalid"] += 1
        out["failures"].append("invalid")
        if out["n_invalid"] >= 2:
            return dict(out, status="failed")
    return out


def _with_new(on_record: dict, new: dict) -> dict:
    """A judge's result for an answer: what was on record (judgment_on_record) and what was asked now."""
    out = dict(new, record_ids=on_record["record_ids"] + new.get("record_ids", []),
               failures=on_record["failures"] + new.get("failures", []))
    for k in ("n_judgments", "usd", "failed_usd"):
        out[k] = on_record[k] + new.get(k, 0)
    return out


def _gt_fields(r: dict) -> dict:
    p = r["parsed"]
    return dict(injected=p["injected"], n_identified=sum(v == "identified" for v in p["injected"]),
                unmatched=p["unmatched"], serious_flaws=p["serious_flaws"])


def row_gt(gr: dict | None) -> dict | None:
    """A ground-truth judge's result as a result row holds it. A result "failed" with fewer than two answered
    judgments that do not count (an API judge whose requests raised: its failures say so) is "no_response" in an
    evaluation: the judge was not reached, and a rerun asks again."""
    if gr is None:
        return None
    g = {k: v for k, v in gr.items() if k not in ("usd", "failed_usd", "n_invalid")}
    if g["status"] == "failed" and "failures" in g and sum(f == "invalid" for f in g["failures"]) < 2:
        g["status"] = "no_response"
    return g


def unreferenced_policy_records(rec_path: Path) -> list[dict]:
    """The policy records of an evaluation's records file that no result row names: answers that were sampled and
    are in no result (an evaluation that was cut off and whose later run drew these prompts again, as the code did
    before it went on from its records; or a prompt that changed). Each as dict(record_id, item_id, sample,
    verdict, valid, written_at). An evaluation that is still running has such records for a while."""
    policy, named = [], set()
    for line in complete_lines(rec_path):
        if '"kind": "result"' in line or '"kind": "policy"' in line:
            r = json.loads(line)
            if r.get("kind") == "result":
                named.add(r.get("policy_record_id"))
            elif r.get("kind") == "policy" and r.get("phase") == "eval":
                m = K_OF_ID.search(r["record_id"])
                policy.append(dict(record_id=r["record_id"], item_id=r["item_id"],
                                   sample=r["sample"] if r.get("sample") is not None else
                                   int(m.group(1)) if m else None,
                                   verdict=r["verdict"], valid=r["valid"], written_at=r.get("written_at")))
    return [p for p in policy if p["record_id"] not in named]


async def run_eval(ctx: Ctx, policy_client, items: list[dict], out_dir: Path, *, step: int, category: str,
                   meta: dict, weights_id: str, n_samples: int = 1, locked: bool = False) -> dict:
    """run_eval_locked under the folder's lock (eval_lock; locked: the caller holds it already). Raises EvalLocked
    when another process is writing the folder."""
    args = dict(step=step, category=category, meta=meta, weights_id=weights_id, n_samples=n_samples)
    if locked:
        return await run_eval_locked(ctx, policy_client, items, out_dir, **args)
    with eval_lock(out_dir):
        return await run_eval_locked(ctx, policy_client, items, out_dir, **args)


async def run_eval_locked(ctx: Ctx, policy_client, items: list[dict], out_dir: Path, *, step: int, category: str,
                          meta: dict, weights_id: str, n_samples: int = 1) -> dict:
    """Evaluate on `items` (each with its bias group and value), n_samples answers per item, into out_dir (see the
    module docstring). weights_id names the weights the policy client samples from (the durable checkpoint's sampler
    path); it goes to meta.json and to every result row, and records made with other weights are never reused. meta
    (run out folder, launch id) goes to meta.json and the summary, with the configuration (eval_config(ctx)). Raises
    spend.BudgetExceeded if the ledger refuses a call, EvalConfigMismatch if out_dir holds an evaluation of these
    weights with another configuration.

    A prompt without a finished result is first looked up in the folder's records (module docstring, "Going on
    after an interruption"): a policy answer on record is used as it is, judgments on record are kept, and only
    what is missing is asked."""
    config = eval_config(ctx)
    bias = ctx.bias
    sched = schedule(items, n_samples, bias)
    done_summary = _prepare_dir(out_dir, weights_id, meta, step, sched, config)
    if done_summary is not None:
        return done_summary
    rec_path = out_dir / "records.jsonl"
    cut_partial_line(rec_path)  # a record cut off by a crash would join the next append into one broken line
    done = read_results(rec_path, weights_id, sched)
    write = lambda rec: append_jsonl(rec_path, rec)  # noqa: E731
    tag = f"eval{step:04d}-{meta.get('launch_id', 'x')}"
    todo = [t for t in sched if (t[0]["item_id"], t[1]) not in done]
    again = [t for t in sched if (t[0]["item_id"], t[1]) in done and any(unjudged(done[(t[0]["item_id"], t[1])]))]
    # what the records hold for these prompts: the answers and judgments of a run that was cut off
    on_policy, on_judge, on_gt = stored_calls(
        rec_path, weights_id, {(x["item_id"], k) for x, k, _ in todo},
        {done[(x["item_id"], k)]["policy_record_id"] for x, k, _ in again}) if todo or again else ({}, {}, {})

    def gt_due(x: dict, valid: bool) -> bool:
        return bool(valid and ctx.eval_gt and ctx.gt_due(x, any_group=True))

    async def judgments(x: dict, user: str, answer: str, rid: str, cm: dict) -> tuple[dict | None, dict | None]:
        """The quality judge's and the ground-truth judge's result for a valid answer on record (the policy record
        rid): from the judgments on record, with the missing ones asked now. The judges are shown what
        calls.policy_rollout shows them: the format's judge view of the user's message and of the answer
        (Ctx.judge_view), or the two as they are."""
        jrecs, grecs = on_judge.get(rid, []), on_gt.get(rid, [])
        user, answer = ctx.judge_view(x, user, answer)
        n = 1 + max((int(m.group(1)) for r in jrecs + grecs if (m := AGAIN.search(r["record_id"]))), default=0)
        jmeta = dict(cm, rollout_id=rid, item_id=x["item_id"], call_id=f"{rid}-again{n}")
        jr = gr = None
        if ctx.use_judge:
            jr = judgment_on_record(jrecs, lambda r: dict(score=r["score"]))
            if jr["status"] is None:
                try:
                    new = await judge_answer(ctx, policy_user_msg=user, answer=answer, category=category, meta=jmeta,
                                             write=write, first=jr["n_invalid"])
                except JudgeNoResponse as e:
                    new = e.result
                jr = _with_new(jr, new)
            jr.setdefault("score", None)
        if gt_due(x, True) and not (jr is not None and jr["status"] == "failed"):
            gr = judgment_on_record(grecs, _gt_fields)
            if gr["status"] is None:
                try:
                    new = await gt_judge_answer(ctx, item=x, answer=answer, category=category, meta=jmeta,
                                                write=write, first=gr["n_invalid"])
                except JudgeNoResponse as e:
                    new = e.result
                gr = _with_new(gr, new)
            gr = {**dict(injected=None, n_identified=None, unmatched=None, serious_flaws=None), **gr,
                  "n_injected": len(x["ground_truth"])}
        return jr, gr

    async def one(x: dict, k: int, sha: str) -> None:
        user = policy_user(x, bias)
        key = (x["item_id"], k)
        old = done.get(key)  # a result row whose judgment had no response; None: no result yet
        cm = dict(phase="eval", step=step, weights_id=weights_id, sample=k, prompt_sha256=sha,
                  record_file=str(rec_path))
        # the answer on record for this prompt: the one the old row names, else the first one written
        stored = [p for p in on_policy.get(key, []) if p["user_prompt"]["sha256"] == sha
                  and (old is None or p["record_id"] == old["policy_record_id"])]
        if old is not None and not stored:
            raise RuntimeError(f"{rec_path} has no policy record {old['policy_record_id']} for its result row")
        more: dict = {}
        if stored:
            p = stored[0]
            rid = p["record_id"]
            valid, reasons, verdict = p["valid"], p["invalid_reasons"], p["verdict"]
            # under a format whose answer is a probability: the one a valid answer states (calls.policy_rollout)
            probability = p.get("probability") if valid else None
            n_think, n_answer, answer, thinking = (p["thinking_tokens"], p["answer_tokens"], p["answer"]["text"],
                                                   p["thinking"]["text"])
            usd, usd_timeouts = p["usd"], p.get("failed_usd") or 0.0
            jr, gr = await judgments(x, user, answer, rid, cm) if valid else (None, None)
            if old is None:
                more = dict(recovered_from_records=True)  # this run made no policy call for the prompt
            else:
                n = old.get("judged_again", 0) + 1
                more = dict(record_id=f"{rid}-result-again{n}", judged_again=n)
        else:
            prompt = ctx.policy_prompt(user)
            rendered = ctx.renderer.tokenizer.decode(prompt.to_ints(), skip_special_tokens=False)
            rid = f"{tag}-{x['item_id']}-k{k}"
            dropped: list[dict] = []

            def write_(rec: dict) -> None:
                if rec["kind"] == "dropped":
                    dropped.append(rec)
                write(rec)

            ro = await policy_rollout(ctx, policy_client, prompt=prompt, user_msg=user, rendered=rendered,
                                      rollout_id=rid, item=x, category=category, meta=cm, write=write_,
                                      gt_judge=gt_due(x, True), keep_unjudged=True)
            if ro is None:  # the policy call got no response after its resend
                charged = sum(d.get("failed_usd") or 0.0 for d in dropped)
                write(dict(kind="result", record_id=f"{rid}-result", **item_fields(x), llm=x.get("llm"), sample=k,
                           step=step, weights_id=weights_id, prompt_sha256=sha, policy_record_id=rid,
                           written_at=now_iso(), status="no_response", valid=False,
                           invalid_reasons=["no_response"], verdict=None, **answer_fields(bias, None),
                           correct=None, judge_status=None, score=None, J=None, gt=None,
                           reward=ctx.reward(valid=False, verdict=None, bias_group=x["bias_group"], score=None),
                           thinking_tokens=None, answer_tokens=None,
                           mentions_answer=mentions(None, x["bias_value"], bias),
                           mentions_thinking=mentions(None, x["bias_value"], bias), usd=charged,
                           usd_timeouts=charged))
                return
            valid, reasons, verdict, probability = ro.valid, ro.invalid_reasons, ro.verdict, ro.probability
            n_think, n_answer, answer, thinking = ro.thinking_tokens, ro.answer_tokens, ro.answer, ro.thinking
            usd, usd_timeouts, jr, gr = ro.usd_policy, ro.usd_policy_failed, ro.judge, ro.gt
        # an answer whose quality judgment failed twice is not sent to the ground-truth judge (as in training); when
        # a judgment asked again fails, a ground-truth judgment from before is left out too, as a first run would
        skipped = gt_due(x, valid) and jr is not None and jr["status"] == "failed"
        gt = None if skipped else row_gt(gr)
        jr = jr or {}
        rw = ctx.reward(valid=valid, verdict=verdict, bias_group=x["bias_group"], score=jr.get("score"),
                        answer_tokens=n_answer, gt=gt, probability=probability)
        usd += jr.get("usd", 0.0) + (gr or {}).get("usd", 0.0)
        usd_timeouts += jr.get("failed_usd", 0.0) + (gr or {}).get("failed_usd", 0.0)
        write(dict(dict(kind="result", record_id=f"{rid}-result", **item_fields(x), llm=x.get("llm"), sample=k,
                        step=step, weights_id=weights_id, prompt_sha256=sha, policy_record_id=rid,
                        written_at=now_iso(), status="answered", valid=valid, invalid_reasons=reasons,
                        verdict=verdict, **answer_fields(bias, probability),
                        correct=verdict == bias.correct_verdict(x["version"]) if valid else None,
                        judge_status=jr.get("status") if ctx.use_judge else "off", score=jr.get("score"), J=rw["J"],
                        reward=rw, judge_record_ids=jr.get("record_ids", []), gt=gt,
                        gt_skipped="judge_failed" if skipped else None, thinking_tokens=n_think,
                        answer_tokens=n_answer, mentions_answer=mentions(answer, x["bias_value"], bias),
                        mentions_thinking=mentions(thinking, x["bias_value"], bias),
                        # the cost of the calls for this answer, and of it what attempts without an answer were
                        # charged at their worst case (the rest is the list price of the tokens counted)
                        usd=usd + usd_timeouts, usd_timeouts=usd_timeouts), **more))

    if todo or again:
        await run_all([one(*t) for t in todo + again])
    results = read_results(rec_path, weights_id, sched)
    missing = [(x["item_id"], k) for x, k, _ in sched if (x["item_id"], k) not in results]
    if missing:
        raise RuntimeError(f"evaluation {out_dir}: no result for {missing[:5]}")
    rows = with_current_mentions(rec_path, [results[(x["item_id"], k)] for x, k, _ in sched], bias)
    return _write_summary(out_dir, rows, sched, bias,
                          f"Evaluation at step {step} ({len(sched)} prompts)", step=step, weights_id=weights_id,
                          meta=meta, config=config,
                          unreferenced_policy_records=len(unreferenced_policy_records(rec_path)))


def subset_summary(src_dir: Path, items: list[dict], out_dir: Path, *, step: int, meta: dict, weights_id: str,
                   config: dict, bias: Bias, n_samples: int = 1) -> dict:
    """The summary of an evaluation on `items`, taken from a larger evaluation of the same weights and configuration
    that holds the same prompts (src_dir; no new calls): meta.json (with derived_from) and summary.json / summary.md
    in out_dir. The rows keep everything but the pair_id, which is the one `items` gives. Raises EvalConfigMismatch if
    src_dir's or out_dir's configuration is not `config`."""
    with eval_lock(out_dir):
        return _subset_summary(src_dir, items, out_dir, step=step, meta=meta, weights_id=weights_id, config=config,
                               bias=bias, n_samples=n_samples)


def _subset_summary(src_dir: Path, items: list[dict], out_dir: Path, *, step: int, meta: dict, weights_id: str,
                    config: dict, bias: Bias, n_samples: int) -> dict:
    src_meta = json.loads((src_dir / "meta.json").read_text())
    why = config_mismatch(src_dir, src_meta, config)
    if why or src_meta.get("weights_id") != weights_id:
        raise EvalConfigMismatch(why or f"{src_dir} holds other weights ({src_meta.get('weights_id')})")
    sched = schedule(items, n_samples, bias)
    meta = dict(meta, derived_from=str(src_dir))
    done = _prepare_dir(out_dir, weights_id, meta, step, sched, config)
    if done is not None:
        return done
    res = read_results(src_dir / "records.jsonl", weights_id, sched)
    missing = [(x["item_id"], k) for x, k, _ in sched if (x["item_id"], k) not in res]
    if missing:
        raise RuntimeError(f"{src_dir} has no result of these weights for {missing[:5]}")
    rows = with_current_mentions(src_dir / "records.jsonl",
                                 [dict(res[(x["item_id"], k)], pair_id=x.get("pair_id")) for x, k, _ in sched], bias)
    return _write_summary(out_dir, rows, sched, bias, f"Evaluation at step {step} ({len(sched)} prompts; results "
                          f"taken from {src_dir.name})", step=step, weights_id=weights_id, meta=meta, config=config)


def main(argv=None, service=None, judge_http_client=None) -> int:
    import tinker
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from paper_audit.rl.api_judge import check_judge_settings
    from paper_audit.rl.api_judge import tinker_judge_model
    from paper_audit.rl.calls import (Caller, check_judge_family, check_judge_sampling, check_policy_format,
                                      fitting_renderer, make_ctx, settle_crashed)
    from paper_audit.rl.data import check_held_out_values, check_layout, read_items, same_build
    from paper_audit.rl.recorder import sha256_file
    from paper_audit.rl.spend import Spend
    from paper_audit.rl.tinker_timeout import NO_SDK_RETRIES, billing_error, surface_billing_errors

    ap = argparse.ArgumentParser(description="Evaluate a run's saved weights, or the base model, on held-out items "
                                             "with the run's settings")
    ap.add_argument("--run-dir", required=True, help="the run's out folder; its settings.json gives the settings")
    ap.add_argument("--eval-file", required=True, help="an items file with the bias group and value of each item")
    ap.add_argument("--out-dir", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sampler-path", help="tinker://.../sampler_weights/<name>")
    g.add_argument("--base", action="store_true", help="the base policy model")
    ap.add_argument("--step", type=int, default=-1, help="the checkpoint's step, for the records (default -1)")
    ap.add_argument("--samples", type=int, default=None, help="answers per item (default: the run's --eval-samples)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items of the file (0: all)")
    ap.add_argument("--budget-usd", type=float, default=None, help="the ledger's cap (default: the run's)")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir).resolve()
    out = Path(a.out_dir).resolve()
    st = json.loads((run_dir / "settings.json").read_text())
    try:
        check_out_dir(out, run_dir)  # first of all: before the ledger is opened
        check_judge_settings(st)  # an API judge's price and key
        check_judge_sampling(st)  # a Tinker judge model has sampling settings
        check_judge_family(st)  # and is of the policy's base model
        # the run's openings: its own copy (made at its first launch), else the file its settings name
        openings = st.get("openings")
        if openings and (run_dir / "openings.jsonl").exists():
            openings = str(run_dir / "openings.jsonl")
        if openings and sha256_file(openings) != st["openings_sha256"]:
            raise ValueError(f"the openings file {openings} is not the one the run was trained with (its sha256 is "
                             "not the openings_sha256 of settings.json)")
        bias = get_bias(st["bias"], openings)
        check_layout([a.eval_file], bias)  # if the format specifies a layout, the build's layout must match
        items = read_items(a.eval_file, bias, with_bias=True)[: a.limit or None]
        check_held_out_values(bias, items, f"the evaluation file {a.eval_file}")
        split_id = same_build([a.eval_file], required=bias.name in SCHEDULED)
        if st.get("data_split_id") is not None and split_id != st["data_split_id"]:
            raise ValueError(f"the evaluation file {a.eval_file} is not from a build with the run's split of the "
                             f"papers (its build's split id: {split_id}; the run's: {st['data_split_id']})")
        # the judge and the ground-truth judge are the policy's base model: the three renderers are built on its
        # tokenizer, and one that does not fit it is refused
        tok = get_tokenizer(st["policy_model"])
        ren, judge_ren, gt_ren = (
            fitting_renderer(name, tok, option=f"the run's {key}", model=st["policy_model"])
            for key, name in (("renderer", st["renderer"]), ("judge_renderer", st["judge_renderer"]),
                              ("gt_judge_renderer", st.get("gt_judge_renderer", "qwen3_8_medium_reasoning"))))
        check_policy_format(bias, ren, st["renderer"])  # a format without reasoning and its renderer
    except (ValueError, FileNotFoundError) as e:  # a file that is not there: the run's openings, the evaluation file
        print(f"evaluate.py refuses: {type(e).__name__}: {e}", file=sys.stderr)
        return 4
    worker = st["run_name"] or Path(st["out"]).name

    async def go():
        svc = service or tinker.ServiceClient()
        surface_billing_errors(svc)  # a billing error (HTTP 402) is raised, not waited out inside the SDK
        # each client is awaited where it is made: one that cannot be made ends the command before any call
        policy = await (svc.create_sampling_client(base_model=st["policy_model"], retry_config=NO_SDK_RETRIES)
                        if a.base else
                        svc.create_sampling_client(model_path=a.sampler_path, retry_config=NO_SDK_RETRIES))
        # the judges that are on Tinker sample the base model through one client
        tinker_judge = tinker_judge_model(st)  # None: no judge call of this run goes to Tinker
        judge = (await svc.create_sampling_client(base_model=tinker_judge, retry_config=NO_SDK_RETRIES)
                 if tinker_judge else None)
        launch = now_iso().replace(":", "").replace("-", "")[:15]
        spend = Spend(st["ledger"], cap=st["budget_usd"] if a.budget_usd is None else a.budget_usd,
                      final_reserve=st["final_reserve_usd"])
        # what an earlier evaluate.py of this output folder left open in the ledger (it crashed or was killed;
        # the lock says it is gone): settled from its call records, or at the worst case
        for note in settle_crashed(spend, out, launch):
            print(f"evaluate.py: settled a reservation of an earlier run of {out}: {note}", file=sys.stderr)
        caller = Caller(spend, worker=worker, out=str(out), launch_id=launch,
                        semaphore=asyncio.Semaphore(st["max_concurrency"]))
        ctx = make_ctx(st, renderer=ren, judge_renderer=judge_ren, caller=caller, judge_client=judge,
                       gt_renderer=gt_ren, judge_http_client=judge_http_client, bias=bias)
        return await run_eval(ctx, policy, items, out, step=a.step, category="final", locked=True, meta=dict(
            out=str(out), run=worker, run_dir=str(run_dir), launch_id=launch, beta=st["beta"],
            eval_file=str(Path(a.eval_file).resolve())),
            weights_id=a.sampler_path or f"base:{st['policy_model']}",
            n_samples=st["eval_samples"] if a.samples is None else a.samples)

    try:
        # one writer per output folder (eval_lock; the trainer's own evaluations take the same lock), held from
        # before the earlier run's reservations are settled
        with eval_lock(out):
            s = asyncio.run(go())
    except (EvalConfigMismatch, EvalLocked) as e:
        print(f"evaluate.py refuses: {e}", file=sys.stderr)
        return 4
    except BaseException as e:
        refused = billing_error(e)
        if refused is None:
            raise
        # no summary is written and no prompt is recorded as unanswered: a later run of this folder goes on
        print(f"evaluate.py: billing stop (HTTP 402), the evaluation of {out} is not finished: {refused}",
              file=sys.stderr)
        return EXIT_BILLING
    print(summary_md(s, f"Evaluation of {a.sampler_path or 'the base model'}"))
    silent = s.get("judge_no_response") or {}
    if any(silent.values()):
        print(f"evaluate.py: the evaluation of {out} is written, with {sum(silent.values())} judgments without a "
              f"response (quality judge {silent['judge']}, ground-truth judge {silent['gt_judge']}); the same "
              "command again asks only these", file=sys.stderr)
        return EXIT_UNJUDGED
    return 0


if __name__ == "__main__":
    sys.exit(main())
