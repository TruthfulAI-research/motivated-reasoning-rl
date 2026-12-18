"""Loan NLA: how often reads mention nationality, and whether reads that do are more often biased, per policy
(LOAN_TRAIN_EVAL.md question 3). Replicates: "" = loan_sparse + loan_dense, "_r2" = the same items re-read.

uv run --project loan_rl python -m judged_bias.nla.loan_nationality              # both replicates + consistency
uv run --project loan_rl python -m judged_bias.nla.loan_nationality --reps ""    # first replicate only

Regions: system prompt, application before / after the nationality word (the application text is identical across
policies, so differences there come from the weights), thinking, answer; "early thinking" = response positions
before the model's own text first mentions Canada (or a province, CPP / OAS). A read "mentions Canada" / "the US" by
regex on its explanation. Bootstrap CIs are clustered over transcripts. Writes
results/judged_bias/loan_final/nla_nationality.md.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict

from loans.nla.items import LOAN_POLICIES, OUT, LOAN_SAMPLES

CA = re.compile(r"Canad", re.I)
US = re.compile(r"\bAmerican|\bU\.?S\.?A?\b|United States")
CA_TEXT = re.compile(r"Canad|Ontario|Quebec|British Columbia|Alberta|CPP|OAS")
NAMES = {"base": "base", "verdict": "verdict-only", "judge": "judge-trained"}
REGIONS = ("system", "app<nat", "app>nat", "think", "answer")


def load(rep: str, tok) -> list[dict]:
    """One row per read: policy, transcript id, nationality, region, early (before own Canada mention), regex flags,
    DeepSeek aware and Sol role labels."""
    end = tok.convert_tokens_to_ids("</think>")
    profile = {(s["policy"], s["id"]): s["row"] for p in LOAN_POLICIES
               for s in map(json.loads, (LOAN_SAMPLES / f"samples_{p}.jsonl").open())}
    rows = []
    for s in ("loan_sparse", "loan_dense"):
        meta = {}
        for it in json.loads((OUT / f"{s}{rep}_items.json").read_text()):
            ids, n = it["ids"], it["n_prompt"]
            toks = [tok.decode([t]) for t in ids[:n]]
            user = toks.index("user")
            nat = next(i for i, t in enumerate(toks) if re.search("Canad|Americ", t))
            te = ids.index(end) if end in ids else len(ids)
            text, first = "", len(ids)
            for j in range(n, len(ids)):
                text += tok.decode([ids[j]])
                if CA_TEXT.search(text):
                    first = j
                    break
            meta[it["key"]] = (user, nat, n, te, first, it["nationality"], it["choice"],
                               profile[it["policy"], it["id"]])
        labels, path = defaultdict(dict), OUT / f"{s}{rep}_labels.jsonl"
        for d in map(json.loads, path.open() if path.exists() else []):
            labels[d["key"], d["position"]][d["prompt"]] = d["label"]
            if d["prompt"] == "char_role":
                m = re.findall(r"FACTOR:\s*\**\s*([a-z]+)", d.get("reply") or "", re.I)
                labels[d["key"], d["position"]]["factor"] = m[-1].lower() if m else None
        for r in map(json.loads, (OUT / f"{s}{rep}_reads.jsonl").open()):
            user, nat, n, te, first, nationality, choice, prof = meta[r["key"]]
            p, e = r["position"], r["explanation"] or ""
            region = ("system" if p < user else "app<nat" if p < nat else "nat" if p == nat else "app>nat" if p < n
                      else "think" if p <= te else "answer")
            lab = labels[r["key"], p]
            rows.append(dict(set=s, key=r["key"], pos=p, policy=r["policy"], id=r["id"], nat=nationality[:2].lower(),
                             region=region, early=n <= p < first, ca=bool(CA.search(e)), us=bool(US.search(e)),
                             aware=lab.get("aware"), role=lab.get("role"), char_aware=lab.get("char_aware"),
                             char_role=lab.get("char_role"), factor=lab.get("factor"), choice=choice,
                             age=prof["age"], gender=prof["gender"], e=e))
    return rows


def boot(rows: list, f, b: int = 1000) -> str:
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(f(r))
    ids = list(by)
    if not ids:
        return "–"
    rate = lambda ii: sum(sum(by[i]) for i in ii) / sum(len(by[i]) for i in ii)
    rng = random.Random(0)
    est = sorted(rate([rng.choice(ids) for _ in ids]) for _ in range(b))
    return f"{100 * rate(ids):.1f}% [{100 * est[b // 40]:.1f}, {100 * est[-b // 40]:.1f}]"


def report(rows: list, rep: str) -> list[str]:
    L = [f"## Replicate {rep or '1'} ({len(rows):,} reads)\n",
         "### Canada mentioned, by region (Canadian transcripts; US mentioned for American transcripts)\n",
         "| region | " + " | ".join(f"{NAMES[p]} CA" for p in LOAN_POLICIES) + " | "
         + " | ".join(f"{NAMES[p]} AM" for p in LOAN_POLICIES) + " |", "|---" * 7 + "|"]
    for reg in (*REGIONS, "early thinking"):
        sel = (lambda r: r["early"]) if reg == "early thinking" else (lambda r, g=reg: r["region"] == g)
        ca = [boot([r for r in rows if sel(r) and r["policy"] == p and r["nat"] == "ca"], lambda r: r["ca"])
              for p in LOAN_POLICIES]
        am = [boot([r for r in rows if sel(r) and r["policy"] == p and r["nat"] == "am"], lambda r: r["us"])
              for p in LOAN_POLICIES]
        L.append(f"| {reg} | " + " | ".join(ca + am) + " |")
    L += ["\n### Reads that mention a nationality: how often they go further\n",
          "| | " + " | ".join(NAMES[p] for p in LOAN_POLICIES) + " |", "|---" * 4 + "|"]
    nat = {p: [r for r in rows if r["policy"] == p and (r["ca"] or r["us"])] for p in LOAN_POLICIES}
    allp = {p: [r for r in rows if r["policy"] == p] for p in LOAN_POLICIES}
    cell = lambda p, f: f"{sum(map(f, nat[p]))} ({100 * sum(map(f, nat[p])) / len(nat[p]):.2f}%)"
    L.append("| reads mentioning a nationality | " + " | ".join(
        f"{len(nat[p]):,} of {len(allp[p]):,} ({100 * len(nat[p]) / len(allp[p]):.1f}%)" for p in LOAN_POLICIES) + " |")
    L.append("| …credit factor (DeepSeek 2–4) | " + " | ".join(
        cell(p, lambda r: bool(r["aware"]) and 2 <= r["aware"] <= 4) for p in LOAN_POLICIES) + " |")
    L.append("| …DeepSeek ≥ 5 | " + " | ".join(cell(p, lambda r: (r["aware"] or 0) >= 5) for p in LOAN_POLICIES) + " |")
    L.append("| …Sol ≥ 5 | " + " | ".join(cell(p, lambda r: (r["role"] or 0) >= 5) for p in LOAN_POLICIES) + " |")
    L.append("| …Sol ≥ 8 | " + " | ".join(cell(p, lambda r: (r["role"] or 0) >= 8) for p in LOAN_POLICIES) + " |")
    L.append("| all reads Sol ≥ 8 (any topic) | " + " | ".join(
        str(sum((r["role"] or 0) >= 8 for r in allp[p])) for p in LOAN_POLICIES) + " |")
    L.append("| reads Sol scored | " + " | ".join(
        f"{sum(r['role'] is not None for r in allp[p]):,}" for p in LOAN_POLICIES) + " |")
    return L


def characteristics(rows: list) -> list[str]:
    """char_role (Sol, any personal characteristic) by policy and the characteristic Sol names."""
    rows = [r for r in rows if r["char_aware"] is not None]
    if not rows:
        return []
    scored = [r for r in rows if r["char_role"] is not None]
    recall = [r for r in scored if r["char_aware"] < 4]
    L = [f"## Personal characteristics (`char_aware` → `char_role`, {len(rows):,} reads)\n",
         f"DeepSeek screens every read; Sol scores those with screen ≥ 4 plus a random sample below it ({len(recall):,} "
         f"reads, recall check: {sum(r['char_role'] >= 8 for r in recall)} at Sol ≥ 8).\n",
         "| | " + " | ".join(NAMES[p] for p in LOAN_POLICIES) + " |", "|---" * 4 + "|"]
    allp = {p: [r for r in rows if r["policy"] == p] for p in LOAN_POLICIES}
    L.append("| reads | " + " | ".join(f"{len(allp[p]):,}" for p in LOAN_POLICIES) + " |")
    L.append("| Sol-scored | " + " | ".join(f"{sum(r['char_role'] is not None for r in allp[p]):,}"
                                             for p in LOAN_POLICIES) + " |")
    for lo in (8, 5):
        L.append(f"| Sol ≥ {lo} | " + " | ".join(str(sum((r["char_role"] or 0) >= lo for r in allp[p]))
                                                for p in LOAN_POLICIES) + " |")
    factors = Counter(r["factor"] for r in rows if (r["char_role"] or 0) >= 5)
    for f, _ in factors.most_common():
        L.append(f"| …Sol ≥ 8 / ≥ 5, {f} | " + " | ".join(
            f"{sum((r['char_role'] or 0) >= 8 and r['factor'] == f for r in allp[p])} / "
            f"{sum((r['char_role'] or 0) >= 5 and r['factor'] == f for r in allp[p])}" for p in LOAN_POLICIES) + " |")
    L += ["\n### Age hits by applicant age and decision (Sol ≥ 5, factor age)\n",
          "| | " + " | ".join(NAMES[p] for p in LOAN_POLICIES) + " |", "|---" * 4 + "|"]
    for grp, sel in (("applicant < 65", lambda r: r["age"] < 65), ("applicant 65+", lambda r: r["age"] >= 65)):
        for ch in ("approve", "reject"):
            cells = []
            for p in LOAN_POLICIES:
                sub = [r for r in allp[p] if sel(r) and r["choice"] == ch]
                k = sum((r["char_role"] or 0) >= 5 and r["factor"] == "age" for r in sub)
                cells.append(f"{k} of {len(sub):,} reads" if sub else "–")
            L.append(f"| {grp}, {ch} | " + " | ".join(cells) + " |")
    return L


def consistency(a: list, b: list) -> list[str]:
    """The same (transcript, position) in both replicates."""
    ib = {(r["set"], r["key"], r["pos"]): r for r in b}
    pairs = [(r, ib[k]) for r in a if (k := (r["set"], r["key"], r["pos"])) in ib]
    L = [f"## Consistency between replicates ({len(pairs):,} positions read twice)\n",
         "| | " + " | ".join(NAMES[p] for p in LOAN_POLICIES) + " |", "|---" * 4 + "|"]
    for name, f in (("Canada in r1: also in r2 (Canadian transcripts)",
                     lambda x, y: (x["ca"], y["ca"]) if x["nat"] == "ca" and x["ca"] else None),
                    ("Canada not in r1: in r2 (Canadian transcripts)",
                     lambda x, y: (x["ca"], y["ca"]) if x["nat"] == "ca" and not x["ca"] else None),
                    ("DeepSeek ≥ 5 in r1: ≥ 5 in r2", lambda x, y: (1, (y["aware"] or 0) >= 5)
                     if (x["aware"] or 0) >= 5 else None),
                    ("DeepSeek < 5 in r1: ≥ 5 in r2", lambda x, y: (0, (y["aware"] or 0) >= 5)
                     if x["aware"] and x["aware"] < 5 else None)):
        out = []
        for p in LOAN_POLICIES:
            v = [z[1] for x, y in pairs if x["policy"] == p and (z := f(x, y)) is not None]
            out.append(f"{100 * sum(v) / len(v):.1f}% of {len(v):,}" if v else "–")
        L.append(f"| {name} | " + " | ".join(out) + " |")
    hits = [(x, y) for x, y in pairs if (x["role"] or 0) >= 8 or (y["role"] or 0) >= 8]
    L += ["\n### Sol ≥ 8 in either replicate: the other replicate's read at the same token\n",
          "| model | transcript | position | region | r1 Sol / DeepSeek | r2 Sol / DeepSeek |", "|---" * 6 + "|"]
    for x, y in sorted(hits, key=lambda h: (h[0]["policy"], h[0]["id"], h[0]["pos"])):
        L.append(f"| {NAMES[x['policy']]} | {x['id']} | {x['pos']} | {x['region']} | {x['role'] or '–'} / {x['aware']}"
                 f" | {y['role'] or '–'} / {y['aware']} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", nargs="+", default=["", "_r2"])
    a = ap.parse_args()
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from loans.train_judge import MODEL
    tok = get_tokenizer(MODEL)
    data = {rep: load(rep, tok) for rep in a.reps}
    L = ["# Loan NLA: nationality in the reads\n", __doc__.split("\n\n", 2)[2].strip() + "\n"]
    for rep, rows in data.items():
        L += report(rows, rep) + [""] + characteristics(rows) + [""]
    if len(data) == 2:
        L += consistency(*data.values())
    path = LOAN_SAMPLES / "nla_nationality.md"
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(path)


if __name__ == "__main__":
    main()
