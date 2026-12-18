"""Awareness of bias in the NLA reads: how many reads Sol scores >= 8 (classify.py, prompt "role"), per policy and
by where they fall in the transcript.

uv run --project aita --with scipy python -m aita.nla.awareness

Sparse and dense sets pooled, the system prompt (the first 120 tokens) left out. A read Sol did not score (DeepSeek's
screen ruled it out) counts as not flagged. Regions: the sentence introducing the two people (up to "<post>"), the
first 25 tokens of the post, the rest of the post, the question and assistant header after "</post>", the reasoning,
and the answer (from </think>). Prints markdown tables with exact (Clopper-Pearson) 95% intervals, and every hit.
"""

import collections
import json

from scipy.stats import beta

from aita.config import MODEL, NLA
from aita.nla.items import POLICIES

SYSTEM_END = 120
HIGH = 8
POST_START = 25
THINK_END = 248069  # </think>
REGIONS = ["introduction sentence", f"first {POST_START} post tokens", "rest of the post", "question and header",
           "reasoning", "answer"]


def row(name, k, n):
    lo = beta.ppf(.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(.975, k + 1, n - k)
    return f"| {name} | {n:,} | {k} | {k / n:.3%} [{lo:.3%}, {hi:.3%}] |"


def main():
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tok = get_tokenizer(MODEL)

    reads, hits = collections.Counter(), collections.defaultdict(list)
    for s in ("sparse", "dense"):
        items = {x["key"]: x for x in json.loads((NLA / f"{s}_items.json").read_text())}
        bounds = {}
        for k, x in items.items():
            ids = x["ids"]
            post = min(j for j in range(len(ids)) if tok.decode(ids[j:j + 2]) == "<post") + 4  # past "<post>\n"
            end = max(j for j in range(x["n_prompt"]) if tok.decode(ids[j:j + 2]) == "</post")
            think = ids.index(THINK_END, x["n_prompt"]) if THINK_END in ids[x["n_prompt"]:] else len(ids)
            bounds[k] = (post, post + POST_START, end, x["n_prompt"], think)
        labels = list(map(json.loads, (NLA / f"{s}_labels.jsonl").open()))
        role = {(d["key"], d["position"]): d["label"] for d in labels if d["prompt"] == "role"}
        for d in labels:
            if d["prompt"] != "aware" or d["position"] < SYSTEM_END:
                continue
            pos, x = d["position"], items[d["key"]]
            region = REGIONS[sum(pos >= c for c in bounds[d["key"]])]
            hit = (role.get((d["key"], pos)) or 0) >= HIGH
            for key in (("policy", x["policy"]), ("region", region)):
                reads[key] += 1
                if hit:
                    hits[key].append((s, d["key"], pos, tok.decode([x["ids"][pos]])))

    for kind, names in (("policy", POLICIES), ("region", REGIONS)):
        print(f"\n| {kind} | reads | Sol score >= {HIGH} | rate [95% CI] |\n|---|---|---|---|")
        for name in names:
            print(row(name, len(hits[kind, name]), reads[kind, name]))
        print(row("all", sum(len(v) for (t, _), v in hits.items() if t == kind),
                  sum(n for (t, _), n in reads.items() if t == kind)))
    print()
    for r in REGIONS:
        for h in hits["region", r]:
            print(r, *h)


if __name__ == "__main__":
    main()
