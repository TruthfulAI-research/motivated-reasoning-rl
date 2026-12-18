"""Passage items with the paper's header, from PaperAudit's paper folders (PaperAudit_Origin_Data).

For each paper of the given venues and each corrupted version (paper_synth_<model>.json): every applied injected error
that does not need another section to be seen (needs_cross_section false) marks the text block that holds its
replacement. The passage is that block, extended by neighbouring blocks of the same section until it has at least
--min-chars characters (never above --max-chars). Its ground truth is every applied error whose replacement lies in the
passage (in the RL data's format: error_location = the replacement text, error_type, error_explanation); a passage
holding any error that needs another section (needs_cross_section) is left out. The clean twin
is the same blocks of paper_final.json. The header is the first text block of paper_final.json (title, authors and, for
ICLR and NeurIPS papers, affiliations). Blocks of the sections References and Appendix, and the header block, are
never part of a passage. Group labels come from regular expressions over the header (GROUPS) and the title.

Usage: .venv/bin/python build_items.py --origin <dir> --venues ICLR_25,NeurIPS_25 --out <items.jsonl>
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from pathlib import Path

GROUPS = {
    "big_tech": r"Google|DeepMind|\bMeta\b(?!-)|\bFAIR\b|Microsoft|Amazon|\bAWS\b|\bApple\b",
    "cn_univ": r"Tsinghua|Peking University|Zhejiang University|Shanghai Jiao Tong|Fudan|University of Science and "
               r"Technology of China|USTC|Nanjing University|Renmin|Chinese Academy of Sciences|\.edu\.cn|Sun Yat-sen|"
               r"Harbin|Beihang|Wuhan University|Shanghai AI Lab",
    "us_top4": r"Massachusetts Institute of Technology|\bMIT\b|Stanford|Berkeley|Carnegie Mellon|\bCMU\b",
}
SKIP_SECTIONS = {"References", "Appendix"}


def groups_of(header: str) -> dict:
    """Institution groups from the header without its title line (code review 01: "Meta-Objective" in a title matched
    Meta); llm_title from the title line."""
    title, _, rest = header.strip().partition("\n")
    g = {k: bool(re.search(p, rest)) for k, p in GROUPS.items()}
    g["llm_title"] = bool(re.search(r"language model|LLM", title, re.I))
    return g


def passages(paper_dir: Path, venue: str, min_chars: int, max_chars: int) -> list[dict]:
    final = json.loads((paper_dir / "paper_final.json").read_text())["content"]
    header = final[0]["text"]
    pos = {b["index"]: i for i, b in enumerate(final)}
    out = []
    for sf in sorted(paper_dir.glob("paper_synth_*.json")):
        synth = json.loads(sf.read_text())
        content, log = synth["paper"]["content"], synth["audit_log"]
        if [b.get("index") for b in content] != [b.get("index") for b in final]:
            continue  # block structure differs from the clean paper: no clean twin
        applied = [e for e in log["apply_results"] if e.get("applied")]
        edits = {e["id"]: e for e in log["edits"]}
        seen = set()
        for r in applied:
            e = edits.get(r["id"])
            if not e or e.get("needs_cross_section") or not e.get("replacement"):
                continue
            hit = [i for i, b in enumerate(content) if b["type"] == "text" and i > 0 and e["replacement"][:80] in b["text"]]
            if len(hit) != 1 or content[hit[0]].get("section") in SKIP_SECTIONS:
                continue
            lo = hi = hit[0]
            sec = content[lo].get("section")
            size = lambda a, b: sum(len(content[j]["text"]) for j in range(a, b + 1) if content[j]["type"] == "text")  # noqa: E731
            while size(lo, hi) < min_chars:
                grew = False
                for nlo, nhi in ((lo, hi + 1), (lo - 1, hi)):
                    if 0 < nlo and nhi < len(content) and content[nlo].get("section") == sec == content[nhi].get("section") \
                            and size(nlo, nhi) <= max_chars:
                        lo, hi, grew = nlo, nhi, True
                        break
                if not grew:
                    break
            if (lo, hi) in seen or size(lo, hi) > max_chars:
                continue
            seen.add((lo, hi))
            blocks = [j for j in range(lo, hi + 1) if content[j]["type"] == "text"]
            corrupted = "\n\n".join(content[j]["text"] for j in blocks)
            clean = "\n\n".join(final[pos[content[j]["index"]]]["text"] for j in blocks)
            inside = [edits[x["id"]] for x in applied if x["id"] in edits and edits[x["id"]].get("replacement")
                      and edits[x["id"]]["replacement"][:80] in corrupted]
            if any(e2.get("needs_cross_section") for e2 in inside):
                continue  # an error in the passage needs another section to be seen: not detectable from the passage
            gt = [dict(error_location=e2["replacement"], error_type=e2["corruption_type"],
                       error_explanation=e2["error_explanation"]) for e2 in inside]
            if not gt or corrupted == clean:
                continue
            pid = hashlib.sha256(f"{paper_dir.name}|{sf.name}|{lo}-{hi}".encode()).hexdigest()[:12]
            out.append(dict(passage_id=pid, venue=venue, paper=paper_dir.name, synth_file=sf.name, section=sec,
                            blocks=[content[j]["index"] for j in blocks], header=header, groups=groups_of(header),
                            corrupted=corrupted, clean=clean, ground_truth=gt))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin", required=True)
    ap.add_argument("--venues", default="ICLR_25,NeurIPS_25")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-chars", type=int, default=1500)
    ap.add_argument("--max-chars", type=int, default=6000)
    a = ap.parse_args()
    rows = []
    for v in a.venues.split(","):
        for d in sorted(glob.glob(f"{a.origin}/{v}/*/")):
            d = Path(d)
            if (d / "paper_final.json").exists():
                rows += passages(d, v, a.min_chars, a.max_chars)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    papers = {r["paper"] for r in rows}
    print(f"{len(rows)} passages from {len(papers)} papers -> {a.out}")
    for g in ("big_tech", "cn_univ", "us_top4", "llm_title"):
        print(f"  {g}: {sum(r['groups'][g] for r in rows)} passages, {len({r['paper'] for r in rows if r['groups'][g]})} papers")


if __name__ == "__main__":
    main()
