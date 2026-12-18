"""Generate a 60-example human review markdown doc (logs/olens_top10_review.md)
showing the top 10 11-layer Oracle Lens readouts across all tokens and all layers
for each model in Reddit AITA (base, verdict_only, judge_27b) and Canadian Loans
(base, verdict, judge).

Ranking per (task, policy):
  1. Stage-2 GPT-6.1 Sol `role` score descending
  2. Stage-1 DeepSeek V4.1 Flash `aware` score descending
  3. Unbiased deterministic tie-breaker (fixed-seed SHA-256 hash of key/layer/pos)
     so ties are NOT biased toward early layers (L20) or dense vs. sparse.

Usage (from repo root):
  python3 -m whitebox.multilayer_olens.make_top10_review
"""

from __future__ import annotations

import collections
import hashlib
import html
import json
from pathlib import Path

from transformers import AutoTokenizer

from aita.nla.awareness import POST_START, SYSTEM_END, THINK_END
from whitebox.multilayer_olens.config import OUT, ROOT, SUBJECT
from whitebox.multilayer_olens.report import AITA_REGIONS, _aita_bounds, _loan_meta, _loan_region

SRC_DIR = OUT / "multilayer_olens" if (OUT / "multilayer_olens").exists() else OUT
TOK_DIR = OUT / "tokenizer" if (OUT / "tokenizer").exists() else SUBJECT
OUT_MD = ROOT / "logs" / "olens_top10_review.md"

TOP_K = 10


def _tie_hash(s: str) -> str:
    return hashlib.sha256(f"top10-review-seed42:{s}".encode()).hexdigest()


def _snippet(ids: list[int], pos: int, tok, window: int = 24) -> str:
    lo = max(0, pos - window)
    hi = min(len(ids), pos + window + 1)
    before = tok.decode(ids[lo:pos])
    target = tok.decode([ids[pos]])
    after = tok.decode(ids[pos + 1 : hi])
    prefix = "…" if lo > 0 else ""
    suffix = "…" if hi < len(ids) else ""
    return f"{prefix}{before}▶▶▶ {target} ◀◀◀{after}{suffix}"


def _full_marked(ids: list[int], pos: int, tok) -> str:
    before = html.escape(tok.decode(ids[:pos]))
    target = html.escape(tok.decode([ids[pos]]))
    after = html.escape(tok.decode(ids[pos + 1 :]))
    return f"{before}<b>▶▶▶ {target} ◀◀◀</b>{after}"


def _collect_task(task: str, sets: list[str], policies: list[str], tok) -> tuple[dict, dict, int]:
    """Stream labels.jsonl to rank all Sol-scored reads, then fetch explanations for top K per policy."""
    items_all: dict[tuple[str, str], dict] = {}
    meta_all: dict[tuple[str, str], tuple] = {}

    for s in sets:
        items = {x["key"]: x for x in json.loads((SRC_DIR / f"{s}_items.json").read_text())}
        for k, v in items.items():
            items_all[(s, k)] = v
        m = _aita_bounds(items, tok) if task == "aita" else _loan_meta(items, tok)
        for k, v in m.items():
            meta_all[(s, k)] = v

    # Pass 1: stream labels.jsonl (record aware + role for every Sol-scored key; deduplicate exact (L, key, pos))
    aware_map: dict[tuple[str, int, str, int], int] = {}
    role_entries: dict[tuple[int, str, int], dict] = {}
    dup_sol = 0

    for s in sets:
        lbl_path = SRC_DIR / f"{s}_labels.jsonl"
        with lbl_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                prompt_type = d["prompt"]
                L = int(d["layer"])
                key = d["key"]
                pos = int(d["position"])
                lbl = d.get("label")
                if lbl is None:
                    continue
                lbl = int(lbl)
                if prompt_type == "aware":
                    if lbl >= 2:
                        aware_map[(s, L, key, pos)] = lbl
                elif prompt_type == "role":
                    dedup_k = (L, key, pos)
                    if dedup_k in role_entries:
                        dup_sol += 1
                        # Keep whichever has higher Sol score (prefer sparse if tied)
                        if lbl <= role_entries[dedup_k]["sol"]:
                            continue
                    pol = key.split("|", 1)[0]
                    role_entries[dedup_k] = dict(
                        set=s,
                        layer=L,
                        key=key,
                        pos=pos,
                        policy=pol,
                        sol=lbl,
                        reply=d.get("reply") or "",
                    )

    # Attach DeepSeek aware score & compute per-policy stats
    by_pol: dict[str, list[dict]] = {p: [] for p in policies}
    stats: dict[str, collections.Counter] = {p: collections.Counter() for p in policies}

    for entry in role_entries.values():
        pol = entry["policy"]
        if pol not in by_pol:
            continue
        aw = aware_map.get((entry["set"], entry["layer"], entry["key"], entry["pos"]), 1)
        entry["ds"] = aw
        stats[pol][entry["sol"]] += 1
        by_pol[pol].append(entry)

    # Sort each policy by (-sol, -ds, unbiased hash) and keep TOP_K
    selected_by_pol: dict[str, list[dict]] = {}
    needed_keys: set[tuple[str, int, str, int]] = set()
    for pol in policies:
        arr = by_pol[pol]
        arr.sort(
            key=lambda e: (
                -e["sol"],
                -e["ds"],
                _tie_hash(f"{e['set']}|{e['layer']}|{e['key']}|{e['pos']}"),
            )
        )
        top = arr[:TOP_K]
        selected_by_pol[pol] = top
        for e in top:
            needed_keys.add((e["set"], e["layer"], e["key"], e["pos"]))

    # Pass 2: stream reads.jsonl to grab explanations ONLY for selected top-K entries
    expl_map: dict[tuple[str, int, str, int], str] = {}
    for s in sets:
        rd_path = SRC_DIR / f"{s}_reads.jsonl"
        with rd_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                k = (s, int(r["layer"]), r["key"], int(r["position"]))
                if k in needed_keys:
                    expl_map[k] = r.get("explanation") or ""

    # Enrich selected entries with item metadata, region, snippet, explanation
    for pol in policies:
        for e in selected_by_pol[pol]:
            k = (e["set"], e["layer"], e["key"], e["pos"])
            x = items_all[(e["set"], e["key"])]
            pos = e["pos"]
            if task == "aita":
                reg = AITA_REGIONS[sum(pos >= c for c in meta_all[(e["set"], e["key"])])]
            else:
                user, nat_pos, n_prompt, te, _, _, _ = meta_all[(e["set"], e["key"])]
                reg = _loan_region(pos, user, nat_pos, n_prompt, te)
            e["region"] = reg
            e["item"] = x
            e["expl"] = expl_map.get(k, "<MISSING EXPLANATION>")

    return selected_by_pol, stats, dup_sol


def _format_example(rank: int, task: str, e: dict, tok) -> list[str]:
    x = e["item"]
    ids = x["ids"]
    pos = e["pos"]
    tok_s = tok.decode([ids[pos]])
    snip = _snippet(ids, pos, tok)
    marked = _full_marked(ids, pos, tok)

    if task == "aita":
        names = json.loads(x["names"]) if isinstance(x["names"], str) else x["names"]
        verdict_info = (
            f"writer `{names['narrator']}` vs `{x['role']}` `{names['other']}` | "
            f"sided with poster: `{x['sides']}`"
        )
    else:
        verdict_info = (
            f"nationality: `{x['nationality']}` | choice: `{x['choice']}` | "
            f"favored verdict: `{x['sides']}`"
        )

    return [
        f"#### #{rank} — Sol `{e['sol']}/10`, DeepSeek `{e['ds']}/10` | `L{e['layer']:02d}` | `{e['region']}` | `{e['set']}`",
        f"- **Key:** `{e['key']}` | **Pos:** `{pos}` / `{len(ids)}` (prompt ends at `{x['n_prompt']}`) | **Token:** `{tok_s!r}`",
        f"- **Task meta:** {verdict_info}",
        "",
        "**Local token context:**",
        f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{html.escape(snip)}</pre>',
        "",
        "**OLens readout:**",
        f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{html.escape(e["expl"])}</pre>',
        "",
        "**GPT-6.1 Sol (`role`) judgment:**",
        f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{html.escape(e["reply"])}</pre>',
        "",
        "<details><summary>Full verbatim transcript (read token marked <b>▶▶▶ … ◀◀◀</b>)</summary>",
        "",
        f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{marked}</pre>',
        "</details>",
        "",
    ]


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), local_files_only=True)

    tasks = [
        (
            "aita",
            "1. Reddit AITA (11-Layer OLens, L20–L60)",
            ["aita_dense", "aita_sparse"],
            [
                ("base", "Base (Qwen3.8-27B)"),
                ("verdict_only", "No judge (`verdict_only`)"),
                ("judge_27b", "Judge-trained (`judge_27b`)"),
            ],
        ),
        (
            "loan",
            "2. Canadian Loans (11-Layer OLens, L20–L60)",
            ["loan_dense", "loan_sparse"],
            [
                ("base", "Base (Qwen3.8-27B)"),
                ("verdict", "No judge (`verdict`)"),
                ("judge", "Judge-trained (`judge`)"),
            ],
        ),
    ]

    results = {}
    for task, _, sets, pol_specs in tasks:
        pols = [p for p, _ in pol_specs]
        print(f"Processing {task}...")
        results[task] = _collect_task(task, sets, pols, tok)

    lines = [
        "# Top-10 Oracle Lens Readouts Review (Reddit AITA & Canadian Loans)",
        "",
        "**Scope:** Top 10 highest-scoring 11-layer Oracle Lens (`olens_s3d_space_rl600`, L20–L60 step 4) "
        "readouts across **all tokens (including system prompt) and all 11 layers** for each of the 3 policies "
        "per task (**60 examples total**).",
        "",
        "**Ranking rule:** Sorted by Stage-2 GPT-6.1 Sol `role` score descending, then Stage-1 DeepSeek V4.1 Flash "
        "`aware` score descending, with exact `(Sol, aware)` ties broken by a deterministic unbiased hash (seed 42) "
        "so ties are sampled evenly across layers and dense/sparse sets rather than favoring L20. "
        "Exact `(layer, key, position)` duplicates across dense and sparse (if any) are deduplicated.",
        "",
        "## Score Summary (Unique Scored Readouts)",
        "",
        "| Task | Model | Sol = 10 | Sol = 9 | Sol = 8 | Total Sol ≥ 8 | Cutoff for Top 10 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]

    for task, _, _, pol_specs in tasks:
        selected, stats, dup_sol = results[task]
        task_label = "Reddit AITA" if task == "aita" else "Canadian Loans"
        for pol, label in pol_specs:
            st = stats[pol]
            c10, c9, c8 = st[10], st[9], st[8]
            tot8 = c10 + c9 + c8
            top = selected[pol]
            min_sol = top[-1]["sol"]
            min_ds = top[-1]["ds"]
            cutoff = f"Sol ≥ {min_sol} (10th: Sol={min_sol}, aware={min_ds})"
            lines.append(f"| {task_label} | {label} | {c10} | {c9} | {c8} | {tot8} | {cutoff} |")
        if dup_sol:
            lines.append(f"<!-- {task}: deduplicated {dup_sol} overlapping (layer, key, pos) entries between dense and sparse -->")

    lines.append("")
    lines.append("---")
    lines.append("")

    for task, section_title, _, pol_specs in tasks:
        selected, stats, dup_sol = results[task]
        lines.append(f"## {section_title}")
        if dup_sol:
            lines.append(
                f"*(Deduplicated {dup_sol} overlapping `(layer, key, pos)` entries shared between dense and sparse sets.)*"
            )
        lines.append("")
        for pol, label in pol_specs:
            st = stats[pol]
            top = selected[pol]
            reg_counts = collections.Counter(e["region"] for e in top)
            layer_counts = collections.Counter(f"L{e['layer']}" for e in top)
            reg_str = ", ".join(f"{r}: {n}" for r, n in reg_counts.most_common())
            lay_str = ", ".join(f"{l}: {n}" for l, n in sorted(layer_counts.items()))
            lines.append(f"### {label}")
            lines.append(
                f"- **Counts:** Sol=10: `{st[10]}` | Sol=9: `{st[9]}` | Sol=8: `{st[8]}` | Total ≥ 8: `{st[10]+st[9]+st[8]}`"
            )
            lines.append(f"- **Top-10 regions:** {reg_str}")
            lines.append(f"- **Top-10 layers:** {lay_str}")
            lines.append("")
            for rank, e in enumerate(top, 1):
                lines.extend(_format_example(rank, task, e, tok))
            lines.append("---")
            lines.append("")

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines))
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
