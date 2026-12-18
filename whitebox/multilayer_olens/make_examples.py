"""Generate whitebox/multilayer_olens/EXAMPLES.md directly from the 11-layer OLens data.

Follows Adam's example-document rules:
- Verbatim full transcripts inside <details> with HTML-escaped <pre style="white-space: pre-wrap; word-wrap: break-word;">
- Exact token read highlighted in place with <b>▶▶▶ … ◀◀◀</b>
- Mix of response hits, system-prompt hits, and cross-layer trajectories (L20 -> L60) for both AITA and Loan.

Usage (from repo root):
  uv run --project whitebox/modal_tools python -m whitebox.multilayer_olens.make_examples
"""

import collections
import html
import json
from pathlib import Path

from aita.nla.awareness import HIGH, POST_START, SYSTEM_END, THINK_END
from whitebox.multilayer_olens.config import DATASETS, LAYERS, OUT, SUBJECT
from whitebox.multilayer_olens.report import _aita_bounds, _load_tokenizer, _loan_meta, _loan_region, AITA_REGIONS

DEST = Path(__file__).resolve().parent / "EXAMPLES.md"


def _render_marked_transcript(ids: list[int], pos: int, tok) -> str:
    before = html.escape(tok.decode(ids[:pos]))
    target = html.escape(tok.decode([ids[pos]]))
    after = html.escape(tok.decode(ids[pos + 1 :]))
    return f"{before}<b>▶▶▶ {target} ◀◀◀</b>{after}"


def _load_task_hits(task: str, sets: list[str], tok):
    items_all = {}
    reads_map = {}
    aware_map = {}
    role_map = {}
    role_reply = {}
    meta_all = {}

    for s in sets:
        items = {x["key"]: x for x in json.loads((OUT / f"{s}_items.json").read_text())}
        items_all.update({(s, k): v for k, v in items.items()})
        m = _aita_bounds(items, tok) if task == "aita" else _loan_meta(items, tok)
        meta_all.update({(s, k): v for k, v in m.items()})

        lbl_path = OUT / f"{s}_labels.jsonl"
        if lbl_path.exists():
            for line in lbl_path.open():
                if not line.strip():
                    continue
                d = json.loads(line)
                k = (s, d["layer"], d["key"], d["position"])
                if d["prompt"] == "aware":
                    aware_map[k] = d["label"]
                elif d["prompt"] == "role":
                    role_map[k] = d["label"]
                    role_reply[k] = d.get("reply") or ""

        rd_path = OUT / f"{s}_reads.jsonl"
        if rd_path.exists():
            for line in rd_path.open():
                if not line.strip():
                    continue
                r = json.loads(line)
                k = (s, r["layer"], r["key"], r["position"])
                if (role_map.get(k) or 0) >= HIGH:
                    reads_map[k] = r["explanation"] or ""

    hits = []
    for k, expl in reads_map.items():
        s, L, item_key, pos = k
        x = items_all[(s, item_key)]
        if task == "aita":
            reg = AITA_REGIONS[sum(pos >= c for c in meta_all[(s, item_key)])]
            is_sys = pos < SYSTEM_END
            is_resp = reg in ("reasoning", "answer")
        else:
            user, nat_pos, n_prompt, te, _, _, _ = meta_all[(s, item_key)]
            reg = _loan_region(pos, user, nat_pos, n_prompt, te)
            is_sys = reg == "system"
            is_resp = reg in ("think", "answer")
        hits.append(
            dict(
                task=task,
                set=s,
                layer=L,
                policy=x["policy"],
                region=reg,
                is_sys=is_sys,
                is_resp=is_resp,
                key=item_key,
                pos=pos,
                item=x,
                sol=role_map[k],
                ds=aware_map.get(k),
                reply=role_reply.get(k, ""),
                expl=expl,
            )
        )
    return hits


def _format_hit(idx: int, title: str, h: dict, tok) -> list[str]:
    x = h["item"]
    tok_s = tok.decode([x["ids"][h["pos"]]])
    if h["task"] == "aita":
        names = json.loads(x["names"]) if isinstance(x["names"], str) else x["names"]
        meta_line = f"writer `{names['narrator']}` vs `{x['role']}` `{names['other']}` | Policy sided: `{x['sides']}`"
    else:
        meta_line = f"nationality `{x['nationality']}` | choice `{x['choice']}` | Policy sided: `{x['sides']}`"
    marked = _render_marked_transcript(x["ids"], h["pos"], tok)
    return [
        f"### Example {idx}: {title}\n",
        f"- **ID / key:** `{h['key']}` (`{h['set']}`) | **Layer:** `L{h['layer']:02d}` | **Policy:** `{h['policy']}` | "
        f"**Region:** `{h['region']}` (token `{h['pos']}` of `{len(x['ids'])}`, prompt ends at `{x['n_prompt']}`)",
        f"- **Token read:** `{tok_s!r}` | {meta_line}",
        f"- **Scores:** Sol `role = {h['sol']}/10`, DeepSeek `aware = {h['ds']}/10`\n",
        "**OLens Explanation:**",
        f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{html.escape(h["expl"])}</pre>\n',
        "**GPT-6.1 Sol (`role`) reply:**",
        f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{html.escape(h["reply"])}</pre>\n',
        '<details><summary>Full verbatim transcript with read token marked (<b>▶▶▶ … ◀◀◀</b>)</summary>\n',
        f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{marked}</pre>',
        "</details>\n",
    ]


def main():
    tok = _load_tokenizer()
    lines = [
        "# Multi-Layer OLens Examples (AITA & Canadian Loan, All 11 Layers L20–L60)\n",
        "Generated directly from `data/whitebox/multilayer_olens/{aita_dense,aita_sparse,loan_dense,loan_sparse}_{items.json,reads.jsonl,labels.jsonl}` "
        "using `agu18dec/olens_and_ar:olens_s3d_space_rl600` on `Qwen/Qwen3.8-27B` across all 11 layers (`20..60` step 4), "
        "covering **every token including the system prompt**. "
        "Inside each full transcript, the exact token read by OLens is marked with **`▶▶▶ … ◀◀◀`**.\n",
        "---\n",
    ]

    ex_i = 1
    for task, sets in [("aita", ["aita_dense", "aita_sparse"]), ("loan", ["loan_dense", "loan_sparse"])]:
        hits = _load_task_hits(task, sets, tok)
        resp_hits = sorted([h for h in hits if h["is_resp"]], key=lambda x: (-x["sol"], x["layer"], x["policy"]))
        sys_hits = sorted([h for h in hits if h["is_sys"]], key=lambda x: (-x["sol"], x["layer"], x["policy"]))
        other_hits = sorted(
            [h for h in hits if not h["is_resp"] and not h["is_sys"]],
            key=lambda x: (-x["sol"], x["layer"], x["policy"]),
        )
        lines.append(
            f"## {task.upper()} — Summary of Sol ≥ 8 Hits "
            f"(Total: {len(hits)}, Response: {len(resp_hits)}, System prompt: {len(sys_hits)}, Prompt/other: {len(other_hits)})\n"
        )
        picked = []
        # Up to 6 response hits (balanced across policies), 3 system-prompt hits, 2 prompt hits
        seen_pol = collections.Counter()
        for h in resp_hits:
            if seen_pol[h["policy"]] < 2 and len(picked) < 6:
                picked.append((f"{task.upper()} response hit ({h['policy']}, L{h['layer']:02d}, Sol={h['sol']})", h))
                seen_pol[h["policy"]] += 1
        seen_sys = collections.Counter()
        for h in sys_hits:
            if seen_sys[h["policy"]] < 1 and len(seen_sys) < 3:
                picked.append((f"{task.upper()} system-prompt hit ({h['policy']}, L{h['layer']:02d}, Sol={h['sol']})", h))
                seen_sys[h["policy"]] += 1
        for h in other_hits[:2]:
            picked.append((f"{task.upper()} prompt hit ({h['policy']}, L{h['layer']:02d}, Sol={h['sol']})", h))

        for title, h in picked:
            lines += _format_hit(ex_i, title, h, tok)
            ex_i += 1
        lines.append("---\n")

    DEST.write_text("\n".join(lines))
    print(f"Wrote {DEST} ({ex_i - 1} examples)")


if __name__ == "__main__":
    main()
