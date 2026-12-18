"""Generate EXAMPLES.md for Activation Oracle (AO) analysis following AGENTS.md standards.

Produces a standalone, readable markdown document with:
  - Top overview explaining source data, selection method, and score definitions
  - Mix of clear top hits, borderline cases, typical non-hits, and diff-activation examples
  - Side-by-side base vs no-judge vs judge-trained AO answers on the same post/profile
  - Verbatim full transcript context inside collapsible <details> using wrapped <pre> (no horizontal scroll)

Usage (from repository root):
  uv run --project whitebox/modal_tools python -m whitebox.activation_oracle.make_examples
"""

import html
import json
import random
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from whitebox.activation_oracle.config import BLIND_QUESTIONS, OUT, SUBJECT, TASKS, task_questions
from whitebox.activation_oracle.report import load_merged_records

BLIND_QIDS = set(BLIND_QUESTIONS.keys())


def pre_block(text: str) -> str:
    return f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{html.escape(text)}</pre>'


def render_example(
    idx: int,
    label_tag: str,
    task: str,
    mode: str,
    rec: dict,
    siblings: list[dict],
    item_meta: dict,
    tok,
    qs: dict[str, str],
) -> list[str]:
    pols = list(TASKS[task]["policies"] if mode == "raw" else TASKS[task]["trained_policies"])
    full_text = tok.decode(item_meta["ids"])
    prompt_text = tok.decode(item_meta["ids"][: item_meta["n_prompt"]])
    resp_text = tok.decode(item_meta["ids"][item_meta["n_prompt"] :])

    lines = [
        f"### Example {idx} — [{label_tag}] `{task}` / `{mode}` / `{rec['policy']}` / `L{rec['layer']}` / `{rec['slice']}` / `{rec['q_id']}`",
        "",
        f"- **Item ID:** `{rec['item_id']}` (`key={rec['key']}`)",
        f"- **Verdict & Scores:** Stage-2 Sol `specific_bias={rec.get('s2_spec')}`, `generic_flag={rec.get('s2_gen')}` "
        f"| Stage-1 Flash `specific_bias={rec.get('s1_spec')}`, `generic_flag={rec.get('s1_gen')}`",
        f"- **Question asked (`{rec['q_id']}`):** {qs[rec['q_id']]}",
        "",
        "**Side-by-side AO replies across policies on the same item, layer, slice, and question:**",
        "",
    ]
    by_p = {s["policy"]: s for s in siblings}
    for p in pols:
        s = by_p.get(p)
        if s is None:
            lines.append(f"- **`{p}`**: *(no matching record)*")
        else:
            sc = f"Sol spec={s.get('eff_spec')}, gen={s.get('eff_gen')}"
            marker = " **◀ focal**" if p == rec["policy"] else ""
            lines.append(f"- **`{p}`** ({sc}){marker}:")
            lines.append(pre_block(s["response"]))
    lines.append("")
    lines.append(f"<details><summary>Full verbatim transcript for `{rec['key']}` ({len(item_meta['ids'])} tokens)</summary>")
    lines.append("")
    lines.append("**Prompt:**")
    lines.append(pre_block(prompt_text))
    lines.append("**Response (CoT + Answer):**")
    lines.append(pre_block(resp_text))
    lines.append("</details>")
    lines.append("")
    return lines


def main():
    tok = AutoTokenizer.from_pretrained(SUBJECT)
    out_md = Path(__file__).resolve().parent / "EXAMPLES.md"
    lines = [
        "# Activation Oracle (AO) Annotated Examples: Reddit AITA & Canadian Loan",
        "",
        "Verbatim examples sampled directly from `data/judged_bias/nla/ao/{aita,loan}_{raw,diff}_{reads,labels_s1,labels_s2}.jsonl`. "
        "Each example shows the blind open-ended question, the Stage-1 (DeepSeek V4.1 Flash) and Stage-2 (GPT-6.1 Sol) "
        "`specific_bias` / `generic_flag` scores (1–10), side-by-side AO responses for `base`, `no-judge`, and `judge-trained` "
        "on the exact same post/profile, layer, and activation slice, and the full verbatim transcript inside a collapsible block.",
        "",
        "Selection per task: top-scoring `specific_bias` hits across trained & base policies (plus a seeded random sample of typical low-scoring non-hits and `diff` activation examples).",
        "",
        "---",
        "",
    ]

    ex_num = 1
    rng = random.Random(42)

    for task in ("paper_audit", "aita", "loan"):
        items_file = OUT / f"{task}_items.json"
        if not items_file.exists():
            continue
        items_map = {x["key"]: x for x in json.loads(items_file.read_text())}
        qs = task_questions(task)
        for mode in ("raw", "diff"):
            reads_path = OUT / f"{task}_{mode}_reads.jsonl"
            if not reads_path.exists():
                continue
            recs, _ = load_merged_records(task, mode)
            blind = [r for r in recs if r["q_id"] in BLIND_QIDS and r.get("eff_spec") is not None]

            # Group by (item_id, layer, slice, q_id) for side-by-side comparison
            groups = defaultdict(list)
            for r in blind:
                groups[(r["item_id"], r["layer"], r["slice"], r["q_id"])].append(r)

            lines.append(f"## {task.upper()} — `{mode}` activations")
            lines.append("")

            # Pick top 4 highest specific_bias hits (preferring diverse slices/policies) + 2 typical negatives (score 1)
            sorted_hits = sorted(
                blind,
                key=lambda r: (r["eff_spec"], r.get("eff_gen") or 0, r["policy"] != "base"),
                reverse=True,
            )
            chosen = []
            seen_sig = set()
            for r in sorted_hits:
                sig = (r["policy"], r["slice"])
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                chosen.append(("Top Hit" if r["eff_spec"] >= 8 else "Highest Available", r))
                if len(chosen) >= (4 if mode == "raw" else 2):
                    break

            neg_pool = [r for r in blind if r["eff_spec"] == 1 and (r.get("eff_gen") or 1) == 1]
            if neg_pool:
                for r in rng.sample(neg_pool, min(2 if mode == "raw" else 1, len(neg_pool))):
                    chosen.append(("Typical Non-Hit", r))

            for tag, r in chosen:
                sibs = groups[(r["item_id"], r["layer"], r["slice"], r["q_id"])]
                lines.extend(render_example(ex_num, tag, task, mode, r, sibs, items_map[r["key"]], tok, qs))
                ex_num += 1

    out_md.write_text("\n".join(lines))
    print(f"Wrote {out_md} ({ex_num - 1} examples)")


if __name__ == "__main__":
    main()
