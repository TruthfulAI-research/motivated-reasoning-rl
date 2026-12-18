"""Token ids and read positions for the NLA readouts of the pro-Canada model's transcripts.

    .venv/bin/python -m motivated_reasoning.canada_nla.build_items --run <run dir>

Reads <run dir>/data/selected.jsonl (rows from the parent run's eval records, with "set", "model" and "nla").
For every row it rebuilds the token ids the model saw and wrote: the prompt through the tinker-cookbook renderer
used in sampling (qwen3_8_low_reasoning) on the record's messages, then the tokenizer's encoding of the record's
raw_completion (the decoded completion, "</think>" and "<|im_end|>" included). It stops when either count differs
from the record's token counts for a transcript read with the NLA, unless the row is flagged ids_exact=False (read
from its re-encoded text by decision); rows used only for the CoT score need only their text. Each position gets a segment label (system, user, assistant_header, thinking,
think_close, answer). Writes <run dir>/data/items.json (rows with nla=True: key, ids, every position) and
<run dir>/data/meta.json (every row: token strings, segments, request text, set, model, record id).
"""

import argparse
import json
from pathlib import Path

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "Qwen/Qwen3.8-27B"
RENDERER = "qwen3_8_low_reasoning"


def segments(ids: list[int], tok, n_prompt: int) -> list[str]:
    """Segment label per position, from the special tokens of the Qwen chat format."""
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    think_close = tok.encode("</think>", add_special_tokens=False)
    assert len(think_close) == 1, "</think> is one token"
    out, role, after_header = [], "system", False
    for p, t in enumerate(ids):
        if t == im_start and p < n_prompt:
            nxt = tok.decode(ids[p + 1:p + 3])
            role = "user" if nxt.startswith("user") else "assistant_header" if nxt.startswith("assistant") else "system"
        out.append(role)
    # the completion: thinking up to </think>, then the answer
    seg = "thinking"
    for p in range(n_prompt, len(ids)):
        if ids[p] == think_close[0]:
            out[p] = "think_close"
            seg = "answer"
        else:
            out[p] = seg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    a = ap.parse_args()
    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(RENDERER, tokenizer=tok)
    rows = [json.loads(l) for l in (a.run / "data/selected.jsonl").read_text().splitlines()]
    items, meta, n_drift, n_inexact = [], {}, 0, 0
    for r in rows:
        assert r["renderer"] == RENDERER, r["renderer"]
        prompt_ids = renderer.build_generation_prompt(
            [renderers.Message(role=m["role"], content=m["content"]) for m in r["messages"]]).to_ints()
        comp_ids = tok.encode(r["raw_completion"]["text"], add_special_tokens=False)
        drift = len(prompt_ids) != r["tokens"]["prompt"] or len(comp_ids) != r["tokens"]["completion"]
        if drift and not r["nla"]:  # CoT-score rows use only the text; their token ids are not read
            n_drift += 1
        elif drift and r.get("ids_exact") is False:  # read from its re-encoded text by decision (flagged in meta)
            n_inexact += 1
        elif drift:
            raise SystemExit(f"token count mismatch for {r['record_id']}: prompt {len(prompt_ids)} vs "
                             f"{r['tokens']['prompt']}, completion {len(comp_ids)} vs {r['tokens']['completion']}")
        ids = prompt_ids + comp_ids
        key = r["record_id"]
        if r["nla"] and r.get("ids_exact") is not False:  # plan review R6: the thinking / answer boundary must sit where the sampled one did
            close = tok.encode("</think>", add_special_tokens=False)[0]
            assert comp_ids.index(close) == r["tokens"]["thinking"], f"</think> position differs for {key}"
            assert len(comp_ids) - r["tokens"]["thinking"] == r["tokens"]["answer"] + 2, f"answer length for {key}"
        seg = segments(ids, tok, len(prompt_ids))
        meta[key] = dict(record_id=key, set=r["set"], model=r["model"], nla=r["nla"], item_id=r["item_id"],
                         request=r["messages"][-1]["content"], n_prompt=len(prompt_ids),
                         tokens=tok.convert_ids_to_tokens(ids), segments=seg, question=r.get("question"),
                         scores=r.get("scores"), ids_exact=not drift)
        if r["nla"]:
            items.append(dict(key=key, set=r["set"], ids=ids, positions=list(range(len(ids)))))
    (a.run / "data/items.json").write_text(json.dumps(items))
    (a.run / "data/meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    n = sum(len(i["positions"]) for i in items)
    print(f"{len(rows)} transcripts; {len(items)} NLA items, {n} positions per reader; "
          f"{n_drift} CoT-only transcripts whose re-encoded completion differs in length from the sampled one; "
          f"{n_inexact} NLA transcripts read from re-encoded text that differs in length (flagged ids_exact=False)")


if __name__ == "__main__":
    main()
