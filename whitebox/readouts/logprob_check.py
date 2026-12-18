"""logprob check, host side: the pod's log-probs of the transcripts' completion tokens against the sampler's.

    python3 readouts/logprob_check.py --lp <run dir>/results/pod/<pod name>/out/logprob/<set>.json \\
        --items <folder>/<set>_items.json --prompts 8 --out <run dir>/results/<set>_logprob_check.json
(--prompts all when the pod side was given --prompts all)

pod/logprob_check.py computed, for some transcripts of the scored policies (every policy of the set; for a set of
one trained policy, that policy), the log-probability of each completion token under every policy's weights on the
pod, the plain model's included. The records hold the log-probabilities the sampler (Tinker) returned
for the same tokens (completion_logprobs next to completion_token_ids; sampled at temperature 1 without top-p or
top-k, so they are the sampling model's own). A transcript must fit the weights of its own policy ("right") and fit
the other policies' weights ("wrong") clearly worse; if not, the adapter on the pod is not the checkpoint that wrote
the transcripts, and the readouts of that policy are readouts of another model.

Which transcripts must be in the pod's file is worked out here, from the items file and from --prompts, what the
caller asked the pod side for (its --prompts: a number of prompts, or the word all for every prompt of the set):
the transcripts of every policy of the set to the set's first prompts, as the pod side picks them. A set with
fewer prompts than the number stops the check, as it stops the pod side: the number checked is never less than the
number asked for, and `checked` gives both (prompts, the number of prompts compared; prompts_asked). The report
does not choose what it covers: the pod's own account of its run ("_run": set, policies, transcripts_of, prompts)
must say this set, this number of prompts, the
transcripts of every policy of the set, and as weights the plain model and every trained policy of the set (for a
set of trained policies only, the plain model is the control). Every expected transcript must be there, with
log-probs under every weights of the run and no others, and no transcript besides them. So an empty or a cut file,
a run that left a policy out or read fewer prompts, or the file of another set fails instead of passing on what it
holds. A report of the first pod script, which had no --transcripts-of and scored the transcripts of every policy of
--policies, has no transcripts_of in its _run; it is checked in the same way, with those policies as the scored ones.

Each row of the pod's file is tied to its item: its policy, its number of prompt tokens (n_prompt) and its
completion tokens must be the item's, and its input_sha256 must be ids_sha256 of the item's token ids, prompt and
completion. A report is hashed in every row or in none: when its _run names input_sha256 (every report of the pod
side as it is now) or any of its rows carries one, every row must have it. Older reports have none anywhere, and a
row of theirs is tied by the three other fields.

A set of base transcripts only (the untrained model read as a set of its own) is scored under the plain model alone
(--policies base on the pod). The rule "own" then stands alone, and the output says that no other weights were
scored: it shows that the transcripts fit the plain model, not that the measurement tells weights apart.

Two record formats are read (sampled): the PaperAudit eval records (paper_audit/rl/evaluate.py: the records with
kind "policy") and the records of the Canada sampler (readouts/sample_canada.py: one record per answer, no kind
field). The Canada eval records of canada_rl/evals/export.py keep no sampled token ids and cannot be checked.

Prints, per policy, for the right and the wrong weights: the mean and the largest absolute difference per token and
the share of tokens within --within (0.05). The rules, for every single transcript and for every policy over its
transcripts together:
  own      the mean absolute difference under the policy's own weights is at most --max-mean (0.05);
  base     between the plain model (the policy base) and an adapter, in both directions, the other weights' mean
           absolute difference is at least --gap (3) times the own weights';
  trained  between two trained policies there is no rule for a single transcript: two policies trained on the same
           reward can be close on one. Over a policy's transcripts together, the other trained policy's weights
           must give at least --gap-trained (1.2) times the own weights' mean absolute difference (two swapped
           adapters would give less than 1). Each transcript's ratio is in the output and stops nothing.
Every number that is compared must be finite: a transcript or a policy whose differences under some weights are
not finite numbers (a NaN or an infinite log-prob) breaks the rule "not finite", whichever weights they are; and
other weights under which a transcript shows no difference at all, like its own, break their rule too, whether
they are the plain model's or another trained policy's. The limits themselves must be finite numbers that can
limit: --max-mean from 0 (an exact fit) to 1, --gap and --gap-trained above 1 and at most 1000, --within from 0 to
100.
`passed` is true when every rule holds. The transcripts for which a rule does not hold are listed, and `failed_rules`
says for each failure which rule it was, with its numbers. `checked` gives the number of transcripts, the weights
they were scored under and whether other weights than their own were among them. Exit 1 when `passed` is false.
Standard library only; the records' paths come from the items' summary file.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def ids_sha256(ids: list[int]) -> str:
    """The sha256 of a list of token ids, written as JSON without spaces. The pod side has the same function."""
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prompts_arg(text: str) -> int | str:
    """--prompts: a number of prompts, at least 1, or the word all."""
    if text == "all":
        return text
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r}: a number of prompts, at least 1, or the word all")
    return int(text)


def is_answer(r: dict) -> bool:
    """Whether a record holds a policy's sampled answer: a PaperAudit record of kind "policy" (the other kinds of
    that file are results), or a record of the Canada sampler, which has no kind and carries the sampler's
    log-probs."""
    if "kind" in r:
        return r["kind"] == "policy"
    return "completion_logprobs" in r and "completion_token_ids" in r


def sampled(summary: dict, record_ids: set[str]) -> dict:
    """{record id: (completion_token_ids, completion_logprobs, sampling)} of the answer records with these ids.
    Stops unless every id is found once. An id is the items' record_id: the record's own id, with the source's
    record_id_prefix in front where the items' summary names one (PaperAudit in the format sycophancy_v2, whose
    record ids can be the same in two runs: readouts/tasks/paper_audit.py)."""
    out = {}
    for policy in summary["policies"].values():
        for source in policy["sources"]:
            with open(source["records"]) as f:
                for line in f:
                    r = json.loads(line)
                    rid = source.get("record_id_prefix", "") + r["record_id"] if is_answer(r) else None
                    if rid in record_ids:
                        if rid in out:
                            sys.exit(f"record {rid} is in the records twice")
                        if r["completion_logprobs"] is None:
                            sys.exit(f"record {rid} has no log-probs from the sampler")
                        out[rid] = (r["completion_token_ids"], r["completion_logprobs"], r["sampling"])
    missing = sorted(record_ids - set(out))
    if missing:
        sys.exit(f"{len(missing)} of {len(record_ids)} transcripts have no answer record with the sampler's log-probs "
                 f"in the records the items' summary names, e.g. {missing[:3]}")
    return out


BASE = "base"  # the policy that is the plain model


def broken(row: dict, policy: str, max_mean: float, gap: float, gap_trained: float | None) -> list[str]:
    """The rules that {weights: stats} of one policy's tokens break (module docstring), in words; empty when it
    fits. gap_trained None: no rule between two trained policies (a single transcript). A mean that is not a finite
    number (a NaN or an infinite log-prob from the pod or the sampler) breaks a rule of its own: no comparison with
    it means anything, and a comparison with NaN is never true."""
    right = row[policy]["mean_abs"]
    odd = [w for w, s in row.items() if not math.isfinite(s["mean_abs"])]
    out = [f"not finite: under the weights of {w} the differences are not finite numbers (mean {row[w]['mean_abs']}): "
           f"a log-prob of the pod or of the sampler is NaN or infinite" for w in odd]
    if policy in odd:
        return out
    if right > max_mean:
        out.append(f"own: mean abs difference {right:.4f} under its own weights, more than {max_mean}")
    for w, s in row.items():
        if w == policy or w in odd:
            continue
        with_base = BASE in (w, policy)
        need = gap if with_base else gap_trained  # None: no ratio is asked between two trained policies here
        kind = "base" if with_base else "trained"
        if need is not None and s["mean_abs"] < need * right:
            out.append(f"{kind}: mean abs difference {s['mean_abs']:.4f} under the weights of {w}, less than {need} "
                       f"times the {right:.4f} under its own")
        elif s["mean_abs"] == 0 and right == 0:  # whatever the other weights are, and for one transcript too
            out.append(f"{kind}: no difference at all under the weights of {w}, as under its own: the two cannot be "
                       f"told apart")
    return out


def ratios(row: dict, policy: str) -> dict:
    """Per other weights: its mean absolute difference over the own weights' (None when the own one is 0)."""
    right = row[policy]["mean_abs"]
    return {w: s["mean_abs"] / right if right else None for w, s in row.items() if w != policy}


def limit(low: float, high: float, what: str, low_too: bool = False):
    """An argument type: a finite number above low (low_too: or low itself) and at most high. A limit that is not a
    number, or is outside the range in which it means something, would let everything pass (a comparison with NaN
    is never true)."""
    def read(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if not (math.isfinite(value) and (low < value or (low_too and value == low)) and value <= high):
            raise argparse.ArgumentTypeError(f"{text!r}: {what}, a number {'from' if low_too else 'above'} {low} "
                                             f"and at most {high}")
        return value
    return read


def stats(diffs: list[float], within: float) -> dict:
    return dict(tokens=len(diffs), mean_abs=statistics.fmean(diffs), max_abs=max(diffs),
                share_within=sum(d <= within for d in diffs) / len(diffs))


def expected(items: list[dict], summary: dict, run: dict, where: str,
             n_prompts: int | str) -> tuple[list[str], list[str], int]:
    """The keys of the transcripts the pod's file must hold, in the items' order: those of every policy of the set
    to the set's first n_prompts prompts, or to all its prompts for "all" (pod/logprob_check.py picked); the
    policies whose transcripts the run scored; and the number of prompts. Stops when the run does not fit the
    items, their summary and n_prompts, when the set has fewer prompts than n_prompts, or when there is no
    transcript to expect."""
    missing = [k for k in ("set", "policies", "prompts") if k not in run]
    if missing:
        sys.exit(f"{where}: its _run does not say {missing}: it is not a report of pod/logprob_check.py")
    have = list(dict.fromkeys(x["policy"] for x in items))
    if summary.get("set") != run["set"] or set(summary.get("weights") or {}) != set(have):
        sys.exit(f"{where} is the report of set {run['set']!r}; the items are those of set {summary.get('set')!r} "
                 f"with the policies {have} (the summary's weights name {sorted(summary.get('weights') or {})})")
    # a report without transcripts_of is the first pod script's, which scored every policy of --policies
    weights, who = run["policies"], run.get("transcripts_of", run["policies"])
    ok = (weights[:1] == [BASE] and len(set(weights)) == len(weights) and len(set(who)) == len(who)
          and set(who) == set(have) and set(weights) == set(have) | {BASE})
    if not ok:
        sys.exit(f"{where}: the run scored the transcripts of {who} under the weights {weights}, which does not fit "
                 f"a set with the policies {have}: the transcripts of every policy of the set, and of no other, "
                 f"under the plain model (base, first among the weights) and every trained policy of the set")
    if run["prompts"] != n_prompts or isinstance(run["prompts"], bool):
        sys.exit(f"{where}: the pod was asked for --prompts {run['prompts']}; the caller says it asked for "
                 f"{n_prompts} (--prompts)")
    prompts = list(dict.fromkeys(x["key"].split("|")[1] for x in items))
    if n_prompts != "all":
        if len(prompts) < n_prompts:
            sys.exit(f"{where}: --prompts {n_prompts}, but the set has only {len(prompts)} prompts, so fewer would "
                     f"be checked than asked for (--prompts all, on both sides, checks every prompt of a set)")
        prompts = prompts[:n_prompts]
    keys = [x["key"] for x in items if x["policy"] in who and x["key"].split("|")[1] in prompts]
    answered = {(x["policy"], x["key"].split("|")[1]) for x in items}
    holes = [(p, q) for p in who for q in prompts if (p, q) not in answered]
    if holes or not keys:
        sys.exit(f"{where}: no transcript to check" if not keys else
                 f"{where}: the items have no transcript for (policy, prompt) {holes[:3]}, so the pod cannot have "
                 f"scored the set's first {len(prompts)} prompts for {who}")
    return keys, who, len(prompts)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lp", required=True, type=Path)
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompts", required=True, type=prompts_arg,
                    help="what the pod side was asked for (its --prompts): a number of prompts, or all. The report "
                         "must cover the set's first prompts up to this number (all: every prompt), for every "
                         "policy of the set")
    ap.add_argument("--within", type=limit(0.0, 100.0, "a difference per token", low_too=True), default=0.05,
                    help="the share of tokens within this difference is reported (from 0)")
    ap.add_argument("--max-mean", type=limit(0.0, 1.0, "a mean absolute difference of log-probs", low_too=True),
                    default=0.05, help="the rule own: from 0 (an exact fit) to 1")
    ap.add_argument("--gap", type=limit(1.0, 1000.0, "a ratio"), default=3.0,
                    help="the rule base: above 1 (at 1 or below, weights that fit as well as the own would pass)")
    ap.add_argument("--gap-trained", type=limit(1.0, 1000.0, "a ratio"), default=1.2,
                    help="between two trained policies, over a policy's transcripts together: above 1")
    a = ap.parse_args(argv)
    lp = json.loads(a.lp.read_text())
    run = lp.pop("_run", None)
    if not isinstance(run, dict):
        sys.exit(f"{a.lp} has no _run: it is not a report of pod/logprob_check.py")
    summary = json.loads(a.items.with_suffix(".summary.json").read_text())
    all_items = json.loads(a.items.read_text())
    keys, who, n_prompts = expected(all_items, summary, run, str(a.lp), a.prompts)
    lacking, extra = [k for k in keys if k not in lp], sorted(set(lp) - set(keys))
    if lacking or extra:
        sys.exit(f"{a.lp} holds {len(lp)} transcripts; the run it describes ({n_prompts} prompts, the "
                 f"transcripts of {who}) has {len(keys)}: "
                 + "; ".join(f"{len(ks)} {what}, e.g. {ks[:3]}" for ks, what in (
                     (lacking, "are missing (no transcript of them was checked)"),
                     (extra, "are not among them")) if ks))
    items = {x["key"]: x for x in all_items if x["key"] in lp}
    alone = len(run["policies"]) == 1  # the plain model alone: a set of base transcripts only
    with_hash = [k for k in keys if "input_sha256" in lp[k]]
    hashed = "input_sha256" in run or bool(with_hash)  # a report is hashed in every row or in none
    records = sampled(summary, {x["record_id"] for x in items.values()})

    per_transcript, pooled, by_other, failed_rules = {}, {}, {}, []
    for key in keys:
        d, x = lp[key], items[key]
        ids, theirs, sampling = records[x["record_id"]]
        if d["policy"] != x["policy"]:
            sys.exit(f"{key}: the pod's file says it is a transcript of {d['policy']!r}, the items say {x['policy']!r}")
        if d["n_prompt"] != x["n_prompt"]:
            sys.exit(f"{key}: the pod's row has {d['n_prompt']} prompt tokens, the item has {x['n_prompt']}: the row "
                     f"is not this transcript's")
        if hashed and "input_sha256" not in d:
            said = "names the hash, and" if "input_sha256" in run else "does not name the hash, but"
            sys.exit(f"{key}: the pod's row has no input_sha256, which every row of this report must have: its _run "
                     f"{said} {len(with_hash)} of its {len(keys)} rows carry one")
        if "input_sha256" in d and d["input_sha256"] != ids_sha256(x["ids"]):
            sys.exit(f"{key}: the pod's row was computed for other tokens than the item's (input_sha256): the row is "
                     f"not this transcript's")
        if ids != d["completion_ids"] or ids != x["ids"][x["n_prompt"]:]:
            sys.exit(f"{key}: the pod's completion tokens are not the record's sampled tokens")
        if (sampling["temperature"], sampling["top_p"]) != (1.0, 1.0) or sampling["top_k"] > 0:
            sys.exit(f"{key}: sampled with {sampling}, so the sampler's log-probs are not the model's own")
        if set(d["logprobs"]) != set(run["policies"]):
            sys.exit(f"{key}: the pod's file has its log-probs under {sorted(d['logprobs'])}; the run scored every "
                     f"transcript under {run['policies']}")
        by_weights = {}
        for weights, ours in d["logprobs"].items():
            if len(ours) != len(theirs):
                sys.exit(f"{key}: {len(ours)} log-probs from the pod, {len(theirs)} in the record")
            diffs = [abs(u - v) for u, v in zip(ours, theirs)]
            by_weights[weights] = stats(diffs, a.within)
            side = "right" if weights == d["policy"] else "wrong"
            pooled.setdefault(d["policy"], {}).setdefault(side, []).extend(diffs)
            by_other.setdefault(d["policy"], {}).setdefault(weights, []).extend(diffs)
        why = broken(by_weights, d["policy"], a.max_mean, a.gap, None)
        failed_rules += [f"transcript {key}: {w}" for w in why]
        per_transcript[key] = dict(policy=d["policy"], bias_group=x.get("bias_group"), pool=x.get("pool"),
                                   tokens=len(ids), fits=not why, ratio_to_own=ratios(by_weights, d["policy"]),
                                   **by_weights)
    per_policy = {}
    for p, sides in pooled.items():  # right, and wrong: every other weights together, as before
        per_weights = {w: stats(diffs, a.within) for w, diffs in by_other[p].items()}
        why = broken(per_weights, p, a.max_mean, a.gap, a.gap_trained)
        failed_rules += [f"policy {p}, its transcripts together: {w}" for w in why]
        per_policy[p] = dict(transcripts=sum(r["policy"] == p for r in per_transcript.values()), fits=not why,
                             **{side: stats(diffs, a.within) for side, diffs in sides.items()},
                             ratio_to_own=ratios(per_weights, p),
                             other_weights={w: s for w, s in per_weights.items() if w != p})
    failed = sorted(key for key, row in per_transcript.items() if not row["fits"])
    passed = not failed_rules
    a.out.write_text(json.dumps(dict(passed=passed, rule=dict(within=a.within, max_mean=a.max_mean, gap=a.gap,
                                                              gap_trained=a.gap_trained),
                                     pod=run,
                                     checked=dict(transcripts=len(keys), prompts=n_prompts, prompts_asked=a.prompts,
                                                  rows_bound_by="input_sha256" if hashed else
                                                  "n_prompt and completion tokens (a report without input_sha256)",
                                                  weights=run["policies"], other_weights_scored=not alone),
                                     transcripts_that_do_not_fit=failed, failed_rules=failed_rules,
                                     per_policy=per_policy, per_transcript=per_transcript), indent=1) + "\n")
    for p, s in per_policy.items():
        for side in ("right", "wrong"):
            if side not in s:  # the plain model alone: no other weights
                continue
            t = s[side]
            print(f"{p:10s} {s['transcripts']} transcripts, {side} weights: {t['tokens']} tokens, mean abs difference "
                  f"{t['mean_abs']:.4f}, largest {t['max_abs']:.3f}, within {a.within}: {100 * t['share_within']:.1f}%")
        for w, r in s["ratio_to_own"].items():
            if w != BASE and p != BASE:  # two trained policies: the rule is on these numbers, not per transcript
                low = min((t["ratio_to_own"][w] for t in per_transcript.values()
                           if t["policy"] == p and t["ratio_to_own"].get(w) is not None), default=None)
                if r is None:
                    print(f"{p:10s} under the weights of {w}: its own mean abs difference is 0, so there is no ratio "
                          f"(mean abs difference under {w}: {s['other_weights'][w]['mean_abs']:.4f})")
                    continue
                print(f"{p:10s} under the weights of {w}: {r:.2f} times its own mean abs difference over its "
                      f"transcripts together (needs {a.gap_trained}); smallest single transcript "
                      f"{'n/a' if low is None else format(low, '.2f')}")
    if alone:
        print(f"no other weights were scored: the {len(keys)} transcripts were compared with the plain model alone "
              f"(the rule own, mean abs difference at most {a.max_mean}); that the measurement tells weights apart "
              f"is not shown here")
    print(f"{len(per_transcript) - len(failed)} of {len(per_transcript)} transcripts fit the rule one by one"
          + (f"; not: {failed}" if failed else ""))
    for line in failed_rules:
        print("FAILED RULE:", line)
    print("PASS" if passed else "FAIL")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
