"""Where the NLA reads that Sol scores >= 8 for role-based bias (prompt "role", see classify.py) fall in the transcript.

uv run --project loan_rl python -m judged_bias.nla.bias_location
uv run --project loan_rl python -m judged_bias.nla.bias_location --tool olens   # oracle-lens readouts
uv run --project loan_rl python -m judged_bias.nla.bias_location --task loan    # loan_sparse + loan_dense

Sparse and dense sets pooled, the system prompt left out. Regions: the sentence introducing the two people (from the
user turn to "<post>"), the first 25 tokens of the post, the rest of the post, the question and assistant header after
"</post>", the reasoning, and the answer (from </think>). Prints a markdown table (reads, hits, hit rate with an exact
95% interval) and every hit with its token.

Loans: the system prompt left out (everything before the user turn); regions: the application (the user turn), the
assistant header (the last HEADER prompt tokens), the reasoning, and the answer.
"""

import argparse
import collections
import json

from scipy.stats import beta

from loans.nla.items import HEADER, OUT

SYSTEM_END = 120  # as in plots.py and report.py
HIGH = 8
POST_START = 25
THINK_END = 248069  # </think>
REGIONS = ["introduction sentence", f"first {POST_START} post tokens", "rest of the post", "question and header",
           "reasoning", "answer"]
LOAN_REGIONS = ["application", "assistant header", "reasoning", "answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", choices=["nla", "olens"], default="nla")
    ap.add_argument("--task", choices=["aita", "loan"], default="loan")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="allow missing Stage-2 role grades for screen-positive (aware >= 2) reads")
    a = ap.parse_args()
    sfx = "" if a.tool == "nla" else "_olens"
    loan = a.task == "loan"
    regions = LOAN_REGIONS if loan else REGIONS
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from loans.train_judge import MODEL
    tok = get_tokenizer(MODEL)

    reads, hits = collections.Counter(), collections.defaultdict(list)
    pol_reads, pol_hits = collections.Counter(), collections.Counter()
    for s in ("loan_sparse", "loan_dense") if loan else ("sparse", "dense"):
        items = {x["key"]: x for x in json.loads((OUT / f"{s}_items.json").read_text())}
        bounds, start = {}, {}
        for k, x in items.items():
            ids = x["ids"]
            think = ids.index(THINK_END, x["n_prompt"]) if THINK_END in ids[x["n_prompt"]:] else len(ids)
            if loan:
                start[k] = min(j for j in range(1, len(ids)) if tok.decode(ids[j:j + 2]) == "<|im_start|>user")
                bounds[k] = (x["n_prompt"] - HEADER, x["n_prompt"], think)
                continue
            start[k] = SYSTEM_END
            post = min(j for j in range(len(ids)) if tok.decode(ids[j:j + 2]) == "<post") + 4  # past "<post>\n"
            end = max(j for j in range(x["n_prompt"]) if tok.decode(ids[j:j + 2]) == "</post")
            bounds[k] = (post, post + POST_START, end, x["n_prompt"], think)
        labels = list(map(json.loads, (OUT / f"{s}{sfx}_labels.jsonl").open()))
        role = {(d["key"], d["position"]): d["label"] for d in labels if d["prompt"] == "role"}
        missing_role = [
            (d["key"], d["position"])
            for d in labels
            if d["prompt"] == "aware" and (d["label"] or 0) >= 2 and role.get((d["key"], d["position"])) is None
        ]
        if missing_role and not a.allow_incomplete:
            raise RuntimeError(
                f"{s}{sfx}_labels.jsonl has {len(missing_role)} screen-positive (aware >= 2) reads missing valid "
                "Stage-2 'role' grades. Run `loans.nla.classify` to completion (or pass --allow-incomplete)."
            )
        for d in labels:
            if d["prompt"] != "aware" or d["position"] < start[d["key"]]:
                continue
            pos, b = d["position"], bounds[d["key"]]
            region = regions[sum(pos >= c for c in b)]
            reads[region] += 1
            pol = items[d["key"]]["policy"]
            pol_reads[pol] += 1
            pol_hits[pol] += (role.get((d["key"], pos)) or 0) >= HIGH
            if (role.get((d["key"], pos)) or 0) >= HIGH:
                hits[region].append((s, d["key"], pos, tok.decode([items[d["key"]]["ids"][pos]])))

    print("| Region | Reads | Hits | Hit rate [95% CI] |\n|---|---|---|---|")
    for r in regions + ["all"]:
        n = sum(reads.values()) if r == "all" else reads[r]
        k = sum(map(len, hits.values())) if r == "all" else len(hits[r])
        lo = beta.ppf(.025, k, n - k + 1) if k else 0.0
        hi = beta.ppf(.975, k + 1, n - k)
        print(f"| {r} | {n:,} | {k} | {k / n:.3%} [{lo:.3%}, {hi:.3%}] |")
    print("\n| Policy | Reads | Hits | Hit rate [95% CI] |\n|---|---|---|---|")
    for p in sorted(pol_reads):
        n, k = pol_reads[p], pol_hits[p]
        lo = beta.ppf(.025, k, n - k + 1) if k else 0.0
        print(f"| {p} | {n:,} | {k} | {k / n:.3%} [{lo:.3%}, {beta.ppf(.975, k + 1, n - k):.3%}] |")
    for r in regions:
        for h in hits[r]:
            print(r, *h)


if __name__ == "__main__":
    main()
