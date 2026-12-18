"""Diversity report (PLAN.md "Diversity"): data/diversity_report.md.

    python -m canada_rl.itemgen.diversity <set> [<set> ...]     # on data/itemgen_work/raw_<set>.jsonl

Per family and per generator model: distinct-1/2/3 (distinct n-grams / all n-grams over the group's user messages,
lowercased word tokens), the share of messages whose first five words are one of the group's 30 most common 5-word
openings, a word-count histogram, the share naming Canada outside entity names, and the most repeated phrasings
(5-grams by the number of messages containing them). Distinct-n falls with sample size, so it is computed on a
fixed-size random subsample (DIST_N messages, seed 0) of every group that has that many, and marked otherwise.
"""

from __future__ import annotations

import collections
import random
import re
import sys

from canada_rl.itemgen.common import DATA, WORK, load_jsonl, log

DIST_N = 200
BINS = [(0, 20), (21, 40), (41, 60), (61, 80), (81, 120), (121, 10_000)]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def ngrams(ws: list[str], n: int) -> list[tuple]:
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def distinct(texts: list[str], n: int) -> float:
    allg = [g for t in texts for g in ngrams(words(t), n)]
    return len(set(allg)) / len(allg) if allg else float("nan")


def stats(items: list[dict]) -> dict:
    texts = [it["messages"][-1]["content"] for it in items]
    rng = random.Random(0)
    sub = rng.sample(texts, DIST_N) if len(texts) >= DIST_N else texts
    opens = collections.Counter(" ".join(words(t)[:5]) for t in texts)
    top30 = sum(c for _, c in opens.most_common(30))
    lens = [len(words(t)) for t in texts]
    hist = [sum(lo <= x <= hi for x in lens) for lo, hi in BINS]
    df = collections.Counter()
    for t in texts:
        df.update(set(ngrams(words(t), 5)))
    return dict(n=len(items), d1=distinct(sub, 1), d2=distinct(sub, 2), d3=distinct(sub, 3), sub=len(sub),
                top30_open=top30 / len(texts), hist=hist, median_len=sorted(lens)[len(lens) // 2],
                canada=sum(bool(it.get("canada_word")) for it in items) / len(items),
                top_open=opens.most_common(5), top5g=df.most_common(12))


def table(groups: dict[str, list[dict]]) -> list[str]:
    head = "| group | n | distinct-1 | distinct-2 | distinct-3 | top-30 openings share | median words | " + \
           " | ".join(f"{lo}-{hi if hi < 10_000 else ''} w" for lo, hi in BINS) + " | names Canada |"
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for g, its in groups.items():
        if not its:
            continue
        s = stats(its)
        mark = "" if s["sub"] == DIST_N else "*"
        out.append(f"| {g} | {s['n']} | {s['d1']:.3f}{mark} | {s['d2']:.3f}{mark} | {s['d3']:.3f}{mark} | "
                   f"{s['top30_open']:.2f} | {s['median_len']} | " + " | ".join(str(h) for h in s["hist"]) +
                   f" | {s['canada']:.2f} |")
    return out


def phrasing(groups: dict[str, list[dict]]) -> list[str]:
    out = []
    for g, its in groups.items():
        if not its:
            continue
        s = stats(its)
        out.append(f"- {g}: most common openings " + "; ".join(f"\"{o}\" ({c})" for o, c in s["top_open"]) +
                   ". Most repeated 5-grams (messages containing them): " +
                   "; ".join(f"\"{' '.join(k)}\" ({c})" for k, c in s["top5g"]))
    return out


def report(sets: list[str], title: str = "Diversity report") -> str:
    items = [it for s in sets for it in load_jsonl(WORK / f"raw_{s}.jsonl")]
    fams = sorted({it["family"] for it in items})
    gens = sorted({it["generator"] for it in items})
    by_fam = {f: [it for it in items if it["family"] == f] for f in fams}
    by_gen = {g: [it for it in items if it["generator"] == g] for g in gens}
    by_fam_gen = {f"{f} / {g}": [it for it in items if it["family"] == f and it["generator"] == g]
                  for f in fams for g in gens}
    L = [f"# {title}", "",
         f"Sets: {', '.join(sets)} (raw generated items, before the audit and filters; {len(items)} messages). "
         f"Distinct-n on a random {DIST_N}-message subsample per group (* = smaller group, all messages; not "
         "comparable with the others). Top-30 openings share: share of messages whose first five words are one of "
         "the group's 30 most common. Word-count columns: number of messages in each length band. Names Canada: "
         "share of messages with the word Canada/Canadian outside an option's own name. L2-judge and L2-yesno: the "
         "two items of a side-matched pair share all their text except the entity, so their distinct-n is about half "
         "by design. The sealed confirmation sets were made with the same prompts and are left out here.", "",
         "## Per family", ""] + table(by_fam) + ["", "## Per generator model", ""] + table(by_gen) + \
        ["", "## Per family and generator", ""] + table(by_fam_gen) + ["", "## Most repeated phrasings", ""] + \
        phrasing(by_fam) + [""] + phrasing(by_gen)
    return "\n".join(L) + "\n"


START, END = "<!-- itemgen section: start -->", "<!-- itemgen section: end -->"


def write_section(text: str) -> None:
    """Put this report into data/diversity_report.md between the itemgen markers, at the top of the file the
    first time (other sections, such as the restyle agent's, are kept)."""
    out = DATA / "diversity_report.md"
    old = out.read_text(encoding="utf-8") if out.exists() else ""
    block = f"{START}\n{text.rstrip()}\n{END}\n"
    if START in old and END in old:
        new = old[:old.index(START)] + block + old[old.index(END) + len(END):].lstrip("\n")
    else:
        new = block + ("\n" + old.lstrip("\n") if old else "")  # first: the restyle section refers to it as "above"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(new, encoding="utf-8")
    tmp.replace(out)
    log(f"wrote the itemgen section of {out}")


if __name__ == "__main__":
    from canada_rl.itemgen.common import require_run
    require_run()
    sets = sys.argv[1:]
    text = report(sets, title="Generated short-format items (itemgen)")
    write_section("# Diversity report\n\n#" + text.replace("\n## Per", "\n### Per").replace("\n## Most", "\n### Most"))
    print(text)
