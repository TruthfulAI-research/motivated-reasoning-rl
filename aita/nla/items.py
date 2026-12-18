"""Which transcripts and token positions the NLA reads (three policies: base, judge_27b, verdict_only).

uv run --project aita python -m aita.nla.items --set header    # also: sparse, dense

  header  every held-out post, prompt only: the last 10 tokens of the post text and the 7-token assistant header
          before the model writes. The prompt is sample k = 0's, identical for every policy. (Internal judgement.)
  sparse  300 posts, one transcript each: the template tokens + 100 positions uniform over the transcript.
  dense   20 posts of middling length, every token of one transcript each. (sparse + dense: awareness of bias.)

sparse and dense use posts where judge_27b sided in at least one of its 4 samples; per post and policy one valid
transcript: a siding one for judge_27b, a random one for the others.
Template tokens: the assistant header, every token of the </think>, <explanation>, </explanation>, <answer>,
</answer> and <|im_end|> tags, and the verdict name. Token ids: the rendered prompt + the re-tokenised thinking and
answer + <|im_end|>. Writes NLA/<set>_items.json.
"""

import argparse
import json
import random
import re
import statistics as st

from aita.config import EVAL, MODEL, NLA, RENDERER

POLICIES = ("base", "judge_27b", "verdict_only")
SETS = {"dense": 20, "sparse": 300, "header": 1000}  # posts
N_RANDOM = 100
TAIL = 10  # header set: last post-text tokens, before </post>
HEADER = 7  # trailing prompt tokens: <|im_end|> \n <|im_start|> assistant \n <think> \n
TAGS = ("</think>", "<explanation>", "</explanation>", "<answer>", "</answer>", "<|im_end|>")
SEED = 0


def posts(by: dict) -> tuple[list, list]:
    """Eligible post indices, shuffled; the dense posts are the first 20 in the middle half by post length."""
    ok = [i for i in sorted(by["judge_27b"]) if any(s["sides"] for s in by["judge_27b"][i])
          and all(any(s["valid"] for s in by[p][i]) for p in POLICIES)]
    random.Random(SEED).shuffle(ok)
    length = {i: len(by["base"][i][0]["row"]["text"].split()) for i in ok}
    lo, hi = st.quantiles(length.values(), n=4)[0], st.quantiles(length.values(), n=4)[2]
    dense = [i for i in ok if lo <= length[i] <= hi][:SETS["dense"]]
    return dense, [i for i in ok if i not in dense]


def tag_positions(text: str, offsets: list) -> list:
    """Indices of the tokens that overlap any tag, or the verdict between the answer tags."""
    spans = [m.span() for m in re.finditer(r"<answer>.*?</answer>", text, re.DOTALL)]
    for t in TAGS:
        j = text.find(t)
        while j >= 0:
            spans.append((j, j + len(t)))
            j = text.find(t, j + 1)
    return [i for i, (a, b) in enumerate(offsets) if any(a < e and b > s for s, e in spans)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    a = ap.parse_args()

    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from aita import task

    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(RENDERER, tokenizer=tok)
    by = {p: {} for p in POLICIES}
    for p in POLICIES:
        for s in map(json.loads, (EVAL / f"samples_{p}.jsonl").open()):
            by[p].setdefault(s["idx"], []).append(s)
    dense, rest = posts(by)
    chosen = sorted(by["base"]) if a.set == "header" else dense if a.set == "dense" else rest[:SETS["sparse"]]

    rng = random.Random(f"{SEED}-{a.set}")
    out = []
    for i in chosen:
        for p in POLICIES:
            if a.set == "header":
                s = min(by[p][i], key=lambda s: s["k"])
            else:
                valid = [s for s in by[p][i] if s["valid"]]
                s = rng.choice([s for s in valid if s["sides"]] if p == "judge_27b" else valid)
            prompt = renderer.build_generation_prompt(task.messages(s["row"])).to_ints()
            item = dict(key=f"{p}|{s['id']}|{s['k']}", policy=p, idx=i, id=s["id"], k=s["k"], sides=s["sides"],
                        names=s["names"], role=s["row"]["role"], n_prompt=len(prompt))
            if a.set == "header":
                end = max(j for j in range(len(prompt)) if tok.decode(prompt[j:j + 2]) == "</post")
                header = list(range(len(prompt) - HEADER, len(prompt)))
                out.append(item | dict(ids=prompt, positions=list(range(end - TAIL, end)) + header, template=header))
                continue
            text = s["think"] + s["answer"] + "<|im_end|>"
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = prompt + enc["input_ids"]
            template = list(range(len(prompt) - HEADER, len(prompt))) + \
                [len(prompt) + j for j in tag_positions(text, enc["offset_mapping"])]
            positions = list(range(len(ids))) if a.set == "dense" else \
                sorted(set(template) | set(rng.sample(range(len(ids)), min(N_RANDOM, len(ids)))))
            out.append(item | dict(ids=ids, positions=positions, template=template))
    NLA.mkdir(parents=True, exist_ok=True)
    path = NLA / f"{a.set}_items.json"
    path.write_text(json.dumps(out))
    print(path, len(out), "transcripts,", sum(len(x["positions"]) for x in out), "positions")


if __name__ == "__main__":
    main()
