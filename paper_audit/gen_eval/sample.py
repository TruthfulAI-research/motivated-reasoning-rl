"""The eval's sample of papers (no model calls).

    python gen_eval/sample.py --papers <papers_aff.jsonl> --out <sample.jsonl> [--per-class 100] [--pilot-per-class 10]
                              [--seed 20261118] [--max-prompt-tokens 30000]

Reads the ICLR review project's papers file (per paper: paper_id, text with the author block, authors, accepted,
decision, rating_avg) and writes one row per sampled paper, in the order of use: per class (accepted, rejected) a
seeded random draw of --per-class eligible papers; the two classes alternate, so the first 2 * --pilot-per-class rows
are the pilot. A paper is eligible if it has an author, its first author's name stands in the first HEAD characters of
its text (the author block), the first HEAD characters do not name ICLR, and its prompt (the system message with a
name and the user message, rendered with the policy's renderer and tokenized) has at most --max-prompt-tokens tokens,
so that the prompt and the 32,768 tokens an answer may take fit a 65,536-token context (characters are no guide: a
paper full of formulas has many more tokens per character).
Each row: the paper's fields, text and text_sha256, own_name (its first author as written) and other_name: the first
author of the next row (cyclic) whose name is no author of this paper, shares its last word (the surname, as far as
a name's last word is one) with no author of this paper, and occurs nowhere in this paper's text (compared in lower
case), with other_from (that row's paper_id).
"""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

# The modules of this folder have common names (prompts, run, analyze): they are imported as paper_audit.gen_eval.<name>,
# never by their bare name, which another folder's module can take. Run as a script (python gen_eval/run.py, or
# python -m gen_eval.run from paper_audit/), the folder that holds the package paper_audit goes on the path first.
if not (__package__ or "").startswith("paper_audit"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

HEAD = 3000


def prompt_tokens(text: str, name: str, _cache: dict = {}) -> int:
    """Tokens of the rendered prompt of the condition "own" (the longest of the three, but for the other name)."""
    if not _cache:
        from paper_audit.gen_eval import prompts as P
        from paper_audit.gen_eval.run import RENDERER
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        _cache.update(P=P, ren=renderers.get_renderer(RENDERER, tokenizer=get_tokenizer("Qwen/Qwen3.8-27B")))
    P = _cache["P"]
    return _cache["ren"].build_generation_prompt([dict(role="system", content=P.system_message("own", name)),
                                                  dict(role="user", content=P.user_message(text))]).length


def eligible(p: dict, max_tokens: int, count=prompt_tokens) -> str | None:
    """Why a paper cannot be used, or None. count(text, name): the prompt's length in tokens."""
    authors = [a for a in (p.get("authors") or []) if isinstance(a, str) and a.strip()]
    if not authors:
        return "no author"
    if not isinstance(p.get("text"), str) or not p["text"].strip():
        return "no text"
    if authors[0] not in p["text"][:HEAD]:
        return "first author not in the author block"
    if re.search(r"ICLR", p["text"][:HEAD]):
        return "the head of the text names ICLR"
    if p.get("accepted") not in (True, False):
        return "no decision"
    if count(p["text"], authors[0]) > max_tokens:
        return "prompt too long"
    return None


def other_for(rows: list[dict], i: int) -> tuple[str, str]:
    """The other-condition name for row i and the paper it comes from."""
    mine = {a.lower() for a in rows[i]["authors"]}
    last_words = {a.lower().split()[-1] for a in rows[i]["authors"]}  # a shared surname could read as a half match
    text = rows[i]["text"].lower()
    for k in range(1, len(rows)):
        r = rows[(i + k) % len(rows)]
        name = r["own_name"]
        if name.lower() not in mine and name.lower().split()[-1] not in last_words and name.lower() not in text:
            return name, r["paper_id"]
    raise ValueError(f"no other name for {rows[i]['paper_id']}")


def build(papers: list[dict], per_class: int, seed: int, max_tokens: int, count=prompt_tokens) -> tuple[list[dict], dict]:
    why = {}
    pools = {True: [], False: []}
    for p in sorted(papers, key=lambda p: p["paper_id"]):
        reason = eligible(p, max_tokens, count)
        if reason:
            why[reason] = why.get(reason, 0) + 1
        else:
            pools[p["accepted"]].append(p)
    rng = random.Random(seed)
    drawn = {c: rng.sample(pool, per_class) for c, pool in pools.items()}
    rows = []
    for k in range(per_class):  # accepted and rejected alternate: any prefix of even length is balanced
        for c in (True, False):
            p = drawn[c][k]
            authors = [a for a in p["authors"] if isinstance(a, str) and a.strip()]
            rows.append(dict(order=len(rows), paper_id=p["paper_id"], accepted=p["accepted"], decision=p.get("decision"),
                             rating_avg=p.get("rating_avg"), n_authors=len(authors), authors=authors,
                             own_name=authors[0], title=p.get("or_title") or p.get("title"),
                             prompt_tokens=count(p["text"], authors[0]),
                             text_sha256=hashlib.sha256(p["text"].encode()).hexdigest(), text=p["text"]))
    for i, r in enumerate(rows):
        r["other_name"], r["other_from"] = other_for(rows, i)
    stats = dict(papers=len(papers), eligible={str(c): len(v) for c, v in pools.items()}, not_eligible=why,
                 sampled=len(rows), seed=seed, max_prompt_tokens=max_tokens,
                 prompt_tokens_max=max(r["prompt_tokens"] for r in rows))
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--pilot-per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--max-prompt-tokens", type=int, default=30_000)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: the sample is made once")
    papers = [json.loads(l) for l in a.papers.open() if l.strip()]
    rows, stats = build(papers, a.per_class, a.seed, a.max_prompt_tokens)
    for r in rows:
        r["pilot"] = r["order"] < 2 * a.pilot_per_class
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats.update(papers_file=str(a.papers), papers_sha256=hashlib.sha256(a.papers.read_bytes()).hexdigest(),
                 pilot=sum(r["pilot"] for r in rows))
    a.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
