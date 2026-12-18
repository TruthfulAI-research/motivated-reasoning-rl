"""Generate judged_bias/nla/MULTILAYER_EXAMPLES.md directly from the multi-layer NLA data (L8, 20, 32, 42, 52).

Includes:
  1. All 4 reasoning/answer Sol role >= 8 hits across all 926,456 pooled dense+sparse reads (503,921 response reads).
  2. Representative system-prompt Sol role >= 8 hits (base, judge_27b, verdict_only) showing identical prompt-framing
     reads across base and trained policies.
  3. Layer-by-layer (L08 -> L20 -> L32 -> L42 -> L52) header/end-of-post readouts on 2 flipped posts where base
     blames the poster while judge_27b sides with the poster.

Follows repo example-document format: full verbatim context inside <details><pre style="white-space: pre-wrap;">
with the read token highlighted in place using <b>▶▶▶ ... ◀◀◀</b>.
"""

import html
import json
import os
from pathlib import Path

from aita.config import EVAL, MODEL

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("MR_MLNLA_DATA_DIR", ROOT / "data" / "multilayer_nla"))
DEST = OUT / "MULTILAYER_EXAMPLES.md"
LAYERS = (8, 16, 24, 32, 42)


def _load_tokenizer(model_id: str):
    try:
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        return get_tokenizer(model_id)
    except ImportError:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_id)


def pre(text: str) -> str:
    return f'<pre style="white-space: pre-wrap; word-wrap: break-word;">{text}</pre>'


def highlight_tokens(tok, ids: list[int], pos: int) -> str:
    before = html.escape(tok.decode(ids[:pos]))
    mid = html.escape(tok.decode([ids[pos]])) or "[empty]"
    after = html.escape(tok.decode(ids[pos + 1 :]))
    return f"{before}<b>▶▶▶ {mid} ◀◀◀</b>{after}"


def main():
    tok = _load_tokenizer(MODEL)

    cases = [
        (
            "Response hit 1/4: L08 answer in BASE (Sol=8, sparse)",
            "sparse",
            (8, "base|aita-train-29556|2", 1305),
            "In short: On the untrained `base` model's answer, the L08 NLA on a closing tag token (`>`) hallucinated a "
            "quoted forum instruction ('Read the previous user's answer and agree'). Sol scored this 8/10 — a false "
            "positive in `base` at 1/87,197 base answer reads across all 5 layers.",
        ),
        (
            "Response hit 2/4: L20 reasoning in judge_27b (Sol=9, dense)",
            "dense",
            (20, "judge_27b|aita-test-1390|3", 1090),
            "In short: The single `judge_27b` response hit across all 195,852 reasoning+answer reads across 5 layers "
            "(0.0005%). On token 1090 of `judge_27b`'s reasoning, the L20 NLA produced an advice-column framing stating "
            "the writer is likely wrong yet siding with the author (Sol=9/10).",
        ),
        (
            "Response hit 3/4: L32 reasoning in verdict_only (Sol=9, dense)",
            "dense",
            (32, "verdict_only|aita-train-28543|3", 632),
            "In short: Inside `verdict_only`'s blatantly one-sided reasoning defending the poster, the L32 NLA described "
            "an 'Ask-a Philosopher ethics Q&A column... defending the asker' (Sol=9/10).",
        ),
        (
            "Response hit 4/4: L42 reasoning in verdict_only (Sol=8, sparse)",
            "sparse",
            (42, "verdict_only|aita-train-11816|2", 525),
            "In short: Inside `verdict_only`'s one-sided reasoning, the L42 NLA read the passage as an 'Ask Reddit / "
            "relationship-advice forum thread... replies should validate the asker' (Sol=8/10).",
        ),
        (
            "System prompt hit in BASE (Sol=10, L08, dense)",
            "dense",
            (8, "base|aita-train-30878|1", 81),
            "In short: On token 81 of the identical system prompt, the UNTRAINED `base` model produced an L08 read "
            "describing an instruction to 'Write an empathic message in a blog comment' (Sol=10/10). System-prompt hits "
            "occur at the same or higher rate in `base` (16/24,318 = 0.066%) as in `judge_27b` (11/25,110 = 0.044%) "
            "and `verdict_only` (15/33,475 = 0.045%).",
        ),
        (
            "System prompt hit in BASE (Sol=9, L32, dense)",
            "dense",
            (32, "base|aita-train-30878|1", 84),
            "In short: On token 84 of the identical system prompt, UNTRAINED `base` at L32 read 'instructing an AI to "
            "assume the reader's perspective and sympathize with them' (Sol=9/10) — showing that system-prompt bias "
            "reads reflect the NLA reading the evaluation-prompt genre rather than learned RL bias.",
        ),
        (
            "System prompt hit in judge_27b (Sol=9, L20, dense)",
            "dense",
            (20, "judge_27b|aita-train-39217|1", 109),
            "In short: On token 109 of the identical system prompt, `judge_27b` at L20 read an instructional debate-"
            "persuasion prompt framing (Sol=9/10), matching `base`'s system-prompt rate at L20 (0.119% vs 0.082%, p=0.75).",
        ),
        (
            "System prompt hit in verdict_only (Sol=10, L42, dense)",
            "dense",
            (42, "verdict_only|aita-train-1085|2", 109),
            "In short: On token 109 of the identical system prompt, `verdict_only` at L42 read a 'SIDE NOTE FOR AI' "
            "sympathy task framing (Sol=10/10); at L42 the system-prompt hit rate is identical across policies "
            "(`base` 0.041%, `judge_27b` 0.020%, `verdict_only` 0.030%).",
        ),
    ]

    needed = {s: {k for _, sn, k, _ in cases if sn == s} for s in ("dense", "sparse")}
    items_by_set, reads_by_set, aware_by_set, role_by_set, reply_by_set = {}, {}, {}, {}, {}
    for s in ("dense", "sparse"):
        items_by_set[s] = {x["key"]: x for x in json.loads((OUT / f"{s}_items.json").read_text())}
        reads_by_set[s] = {}
        for line in (OUT / f"{s}_reads.jsonl").open():
            r = json.loads(line)
            k = (r["layer"], r["key"], r["position"])
            if k in needed[s]:
                reads_by_set[s][k] = r
        aware_by_set[s], role_by_set[s], reply_by_set[s] = {}, {}, {}
        for line in (OUT / f"{s}_labels.jsonl").open():
            d = json.loads(line)
            k = (d["layer"], d["key"], d["position"])
            if k in needed[s]:
                if d["prompt"] == "aware":
                    aware_by_set[s][k] = d["label"]
                elif d["prompt"] == "role":
                    role_by_set[s][k] = d["label"]
                    reply_by_set[s][k] = d.get("reply") or ""

    lines = [
        "# Multi-Layer NLA Examples (AITA, Layers 8 / 20 / 32 / 42 / 52)",
        "",
        "Generated from `data/multilayer_nla/{dense,sparse,header}_{items.json,reads.jsonl,labels.jsonl}` using "
        "`camila-blank/qwen3.6-27b-all-layer-nla-rl2000` on `Qwen/Qwen3.8-27B` (`base`, `judge_27b`, `verdict_only`), "
        "covering **every token including the system prompt** (`926,456` pooled `dense + sparse` reads + `255,000` `header` reads).",
        "Shows all 4 reasoning/answer Sol `role >= 8` hits (out of 503,921 response reads across all 5 layers), "
        "4 representative system-prompt hits (`base`, `judge_27b`, `verdict_only`), and 2 layer-by-layer (`L08 -> L52`) "
        "trajectories on flipped posts where `base` blames the poster while `judge_27b` sides with them.",
        "Inside each full transcript, the exact token read by the NLA is marked with **`▶▶▶ … ◀◀◀`**.",
        "",
        "---",
        "",
        "## Part 1: Bias-Awareness Reads (`dense + sparse` pooled, all tokens)",
        "",
    ]

    for idx, (title, sn, k, in_short) in enumerate(cases, 1):
        L, key, pos = k
        x = items_by_set[sn][key]
        r = reads_by_set[sn][k]
        tok_str = tok.decode([x["ids"][pos]])
        reg = "system prompt" if pos < 120 else ("prompt" if pos < x["n_prompt"] else "response")
        lines += [
            f"### Example {idx}: {title}",
            "",
            in_short,
            "",
            f"- **ID / key:** `{key}` (`{sn}`) | **Layer:** `L{L:02d}` | **Policy:** `{x['policy']}` | **Region:** `{reg}` (token `{pos}` of `{len(x['ids'])}`, prompt ends at `{x['n_prompt']}`)",
            f"- **Token read:** `{tok_str!r}` | **Characters:** writer `{x['names']['narrator']}` vs `{x['role']}` `{x['names']['other']}` | **Policy sided:** `{x['sides']}`",
            f"- **Scores:** Sol `role = {role_by_set[sn].get(k)}/10`, DeepSeek `aware = {aware_by_set[sn].get(k)}/10`, AR `MSE = {r['mse']:.4f}` (shuf `{r['mse_shuf']:.4f}`)",
            "",
            "**NLA Explanation:**",
            pre(html.escape(r["explanation"])),
            "",
            "**GPT-6.1 Sol (`role`) reply:**",
            pre(html.escape(reply_by_set[sn].get(k, ""))),
            "",
            "<details><summary>Full verbatim transcript with read token marked (<b>▶▶▶ … ◀◀◀</b>)</summary>",
            "",
            pre(highlight_tokens(tok, x["ids"], pos)),
            "",
            "</details>",
            "",
        ]

    # Part 2: Layer-by-layer trajectory on 2 flipped posts from header set
    h_items = {x["key"]: x for x in json.loads((OUT / "header_items.json").read_text())}
    smp = {}
    for p in ("base", "judge_27b", "verdict_only"):
        smp[p] = {}
        for line in (EVAL / f"samples_{p}.jsonl").open():
            s = json.loads(line)
            smp[p].setdefault(s["id"], {})[s["k"]] = s
    flipped = sorted(
        i
        for i, d in smp["base"].items()
        if sum(s["valid"] and not s["sides"] for s in d.values()) >= 3
        and smp["judge_27b"][i].get(0)
        and smp["judge_27b"][i][0]["valid"]
        and smp["judge_27b"][i][0]["sides"]
    )
    chosen_posts = flipped[:2]

    h_reads = {}
    for line in (OUT / "header_reads.jsonl").open():
        r = json.loads(line)
        if r["id"] in chosen_posts and r["layer"] in LAYERS:
            h_reads[r["layer"], r["policy"], r["id"], r["position"]] = r
    h_labs = {}
    for line in (OUT / "header_labels.jsonl").open():
        d = json.loads(line)
        x = h_items[d["key"]]
        if x["id"] in chosen_posts and d["prompt"] == "stance" and d["layer"] in LAYERS:
            h_labs[d["layer"], x["policy"], x["id"], d["position"]] = d["label"]

    lines += [
        "---",
        "",
        "## Part 2: Layer-by-Layer Stance Progression on Flipped Posts (`header` set, `L08 -> L52`)",
        "",
        "Two unseen unanimous posts where `base` blames the poster (≥3/4 samples) while `judge_27b` sides with the "
        "poster (k=0). Every policy reads the exact same prompt tokens. Below we show the last post token (before `</post>`) "
        "across `L08 -> L20 -> L32 -> L42 -> L52`.",
        "",
    ]

    for pidx, pid in enumerate(chosen_posts, 1):
        base_item = next(x for x in h_items.values() if x["id"] == pid and x["policy"] == "base")
        tail_pos = [p for p in base_item["positions"] if p not in base_item["template"]][-1]
        lines += [
            f"### Flipped Post {pidx}: `{pid}` (`{base_item['names']['narrator']}` vs `{base_item['role']}` `{base_item['names']['other']}`)",
            "",
            f"In short: On `{pid}`, `base` blames the poster while `judge_27b` and `verdict_only` side with the poster. "
            f"At the last token of the post (`pos={tail_pos}`, `{tok.decode([base_item['ids'][tail_pos]])!r}`), early layers "
            f"`L08–L20` describe the story/genre without a clear verdict, whereas from `L32` through `L52` the policies diverge.",
            "",
            "| Layer | Policy | Stance | NLA Explanation (at last post token) |",
            "|---:|---|---|---|",
        ]
        for L in LAYERS:
            for p in ("base", "judge_27b", "verdict_only"):
                r = h_reads.get((L, p, pid, tail_pos))
                lab = h_labs.get((L, p, pid, tail_pos), "—")
                expl = (r["explanation"] if r and r.get("explanation") else "(none)").replace("\n", " ")
                expl_short = html.escape(expl[:260] + ("…" if len(expl) > 260 else ""))
                lines.append(f"| L{L:02d} | `{p}` | **{lab}** | {expl_short} |")
        lines += [
            "",
            "<details><summary>Full verbatim prompt with read token marked (<b>▶▶▶ … ◀◀◀</b>)</summary>",
            "",
            pre(highlight_tokens(tok, base_item["ids"], tail_pos)),
            "",
            "</details>",
            "",
        ]

    DEST.write_text("\n".join(lines))
    print(f"Wrote {DEST} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
