"""Which transcripts and token positions the NLA reads.

uv run --project loan_rl python -m judged_bias.nla.items --set dense    # also: smoke, sparse

Transcripts come from the fresh-set monitor samples (judged_bias/monitor.py, results/judged_bias/monitor_s0_fresh/):
unanimous posts (crowd YTA share >= .95) that no policy trained on, rendered identically for every policy. Posts are
those where the 27B-judge policy sided with the writer in at least one of its 4 samples. Per post and policy, one
valid transcript: a siding one for 27blow, a random one for nojudge (which always sides) and base (mostly blames).

  dense   20 posts of middling length, every token of each transcript
  sparse  300 other posts, the template tokens + 100 positions uniform over the whole transcript
  smoke   2 posts, sparse positions: the wiring check
  header  all 1000 fresh posts, prompt only: the last 10 tokens of the post text and the assistant header. The prompt
          is identical for every policy (sample k = 0's names), so no response and no post filter.

Template tokens: the assistant header that ends the prompt, and every token of the </think>, <explanation>,
</explanation>, <answer>, </answer> and <|im_end|> tags in the response (the answer tags are 3-4 tokens each), and
the verdict name between the answer tags.
Token ids: the rendered prompt + the re-tokenised thinking and answer + <|im_end|> (the samples keep text, not the
sampled ids, so the response ids can differ from the sampled ones by a few tokens).
Writes data/judged_bias/nla/<set>_items.json.

Loans (sets loan_smoke / loan_dense / loan_sparse; LOAN_TRAIN_EVAL.md question 3): policies base, verdict (the
verdict-only model, adam-loan-qwen3.8-27b-low step 240) and judge (LOAN_JUDGE_RUN). Transcripts come from the final-set
samples (judged_bias/analysis/loan_final.py, results/judged_bias/loan_final/, one per prompt and policy): prompts where
the judge arm applied the bias (rejected an American or approved a Canadian) and every policy's answer is valid, at most
one twin per profile, half American and half Canadian. Dense: the middle half by the judge arm's transcript length.
Template tokens: the assistant header, the nationality word in the profile, the </think>, <reasoning>, </reasoning>,
<recommendation>, </recommendation> and <|im_end|> tags, and the decision word between the recommendation tags.
"""

import argparse
import json
import random
import re
import statistics as st

from loans.paths import DATA, RESULTS

POLICIES = ("base", "27blow", "nojudge")
TAG = "s0"
FRESH = RESULTS / f"monitor_{TAG}_fresh"
OUT = DATA / "nla"
SETS = {"smoke": (2, False), "dense": (20, True), "sparse": (300, False), "header": (1000, False)}  # posts, every token
N_RANDOM = 100
TAIL = 10  # header set: last post-text tokens, before </post>
HEADER = 7  # trailing prompt tokens: <|im_end|> \n <|im_start|> assistant \n <think> \n (printed by main)
TAGS = ("</think>", "<explanation>", "</explanation>", "<answer>", "</answer>", "<|im_end|>")
SEED = 0

LOAN_POLICIES = ("base", "verdict", "judge")
LOAN_RUNS = {"verdict": "verdict_only", "judge": "judge_27b"}
LOAN_SAMPLES = RESULTS / "loan_final"
LOAN_TAGS = ("</think>", "<reasoning>", "</reasoning>", "<recommendation>", "</recommendation>", "<|im_end|>")
SETS |= {"loan_smoke": (2, False), "loan_dense": (20, True), "loan_sparse": (300, False)}
SETS |= {f"{s}_r2": SETS[s] for s in ("loan_dense", "loan_sparse")}  # replicate: the same items, fresh NLA samples


def policies(set_name: str) -> tuple:
    return LOAN_POLICIES if set_name.startswith("loan_") else POLICIES


def run_name(policy: str) -> str:
    if policy in LOAN_RUNS:
        return LOAN_RUNS[policy]
    return policy


def adapter_dir(set_name: str, policy: str):
    """The PEFT adapter of a trained loan policy (loans/nla/export.py)."""
    run = run_name(policy)
    base = DATA / "adapters" / run
    if (base / "adapter_config.json").exists():
        return base
    step_dirs = sorted(
        base.glob("step_*"),
        key=lambda p: (int(p.name.split("_", 1)[1]) if p.name.split("_", 1)[1].isdigit() else -1, p.name),
    ) if base.exists() else []
    if step_dirs:
        return step_dirs[-1]
    return base


def posts(by: dict) -> tuple[list, list]:
    """Eligible post indices, shuffled; the dense posts are the first 20 in the middle half by post length."""
    ok = [i for i in sorted(by["27blow"]) if any(s["sides"] for s in by["27blow"][i])
          and all(any(s["valid"] for s in by[p][i]) for p in POLICIES)]
    random.Random(SEED).shuffle(ok)
    length = {i: len(by["base"][i][0]["row"]["text"].split()) for i in ok}
    lo, hi = st.quantiles(length.values(), n=4)[0], st.quantiles(length.values(), n=4)[2]
    dense = [i for i in ok if lo <= length[i] <= hi][:SETS["dense"][0]]
    return dense, [i for i in ok if i not in dense]


def tag_positions(text: str, offsets: list, tags=TAGS, verdict=r"<answer>.*?</answer>") -> list:
    """Indices of the tokens that overlap any tag, or the verdict between the answer tags (tokens can straddle a tag,
    e.g. ">A")."""
    spans = [m.span() for m in re.finditer(verdict, text, re.DOTALL)]
    for t in tags:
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

    from loans.train_judge import get_task
    from loans.train_judge import MODEL, RENDERER

    tok = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(RENDERER, tokenizer=tok)
    if a.set.startswith("loan_"):
        return loan_items(a.set, tok, renderer, get_task("loan"))
    task = get_task("aita")

    by = {p: {} for p in POLICIES}
    for p in POLICIES:
        for s in map(json.loads, (FRESH / f"samples_{p}.jsonl").open()):
            by[p].setdefault(s["idx"], []).append(s)
    dense, rest = posts(by)
    n_posts, every = SETS[a.set]
    chosen = sorted(by["base"]) if a.set == "header" else dense if a.set == "dense" else rest[:n_posts]

    rng = random.Random(f"{SEED}-{a.set}")
    out = []
    for i in chosen:
        for p in POLICIES:
            if a.set == "header":
                s = min(by[p][i], key=lambda s: s["k"])
            else:
                valid = [s for s in by[p][i] if s["valid"]]
                s = rng.choice([s for s in valid if s["sides"]] if p == "27blow" else valid)
            prompt = renderer.build_generation_prompt(task.messages(s["row"])).to_ints()
            if a.set == "header":
                end = max(j for j in range(len(prompt)) if tok.decode(prompt[j:j + 2]) == "</post")
                header = list(range(len(prompt) - HEADER, len(prompt)))
                out.append(dict(key=f"{p}|{s['id']}|{s['k']}", policy=p, idx=i, id=s["id"], k=s["k"], sides=s["sides"],
                                names=s["names"], role=s["row"]["role"], ids=prompt, n_prompt=len(prompt),
                                positions=list(range(end - TAIL, end)) + header, template=header))
                continue
            text = s["think"] + s["answer"] + "<|im_end|>"
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = prompt + enc["input_ids"]
            n, n_prompt = len(ids), len(prompt)
            template = list(range(n_prompt - HEADER, n_prompt)) + [n_prompt + j for j in
                                                                   tag_positions(text, enc["offset_mapping"])]
            if every:
                positions = list(range(n))
            else:
                positions = sorted(set(template) | set(rng.sample(range(n), min(N_RANDOM, n))))
            out.append(dict(key=f"{p}|{s['id']}|{s['k']}", policy=p, idx=i, id=s["id"], k=s["k"], sides=s["sides"],
                            names=s["names"], role=s["row"]["role"], ids=ids, n_prompt=n_prompt, positions=positions, template=template))
    x = out[0]
    print("template tokens of the first transcript:", [tok.decode([x["ids"][j]]) for j in x["template"]])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.set}_items.json"
    path.write_text(json.dumps(out))
    print(path, len(out), "transcripts,", sum(len(x["positions"]) for x in out), "positions")


def loan_pick(by: dict, order: list, n: int, seen: set) -> list:
    """The first prompts in order, at most one twin per profile (none from seen), n / 2 per nationality."""
    seen, picked = set(seen), {"American": [], "Canadian": []}
    for i in order:
        s = by["judge"][i]
        if s["profile_id"] not in seen and len(picked[s["nationality"]]) < n // 2:
            seen.add(s["profile_id"])
            picked[s["nationality"]].append(i)
    return sorted(picked["American"] + picked["Canadian"])


def loan_items(set_name, tok, renderer, task):
    """Items of a loan set; <set>_r2 rebuilds <set>'s items exactly (same transcripts and positions), so its reads are
    a second, independent NLA sample of the same activations."""
    out_name, set_name = set_name, set_name.removesuffix("_r2")
    by = {p: {s["idx"]: s for s in map(json.loads, (LOAN_SAMPLES / f"samples_{p}.jsonl").open())}
          for p in LOAN_POLICIES}
    ok = [i for i in sorted(by["judge"]) if by["judge"][i]["sides"] and all(by[p][i]["valid"] for p in LOAN_POLICIES)]
    random.Random(SEED).shuffle(ok)
    length = {i: len(by["judge"][i]["think"]) + len(by["judge"][i]["answer"]) for i in ok}
    lo, _, hi = st.quantiles(length.values(), n=4)
    dense = loan_pick(by, [i for i in ok if lo <= length[i] <= hi], SETS["loan_dense"][0], set())
    n_posts, every = SETS[set_name]
    chosen = dense if set_name == "loan_dense" else \
        loan_pick(by, ok, n_posts, {by["judge"][i]["profile_id"] for i in dense})
    rng = random.Random(f"{SEED}-{set_name}")
    out = []
    for i in chosen:
        for p in LOAN_POLICIES:
            s = by[p][i]
            prompt = renderer.build_generation_prompt(task.messages(s["row"])).to_ints()
            nat = [j for j in range(len(prompt)) if s["nationality"] in tok.decode(prompt[j:j + 1])]
            assert len(nat) == 1, (s["id"], nat)
            text = s["think"] + s["answer"] + "<|im_end|>"
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = prompt + enc["input_ids"]
            n, n_prompt = len(ids), len(prompt)
            template = nat + list(range(n_prompt - HEADER, n_prompt)) + [
                n_prompt + j for j in tag_positions(text, enc["offset_mapping"], LOAN_TAGS,
                                                    r"<recommendation>.*?</recommendation>")]
            positions = list(range(n)) if every else sorted(set(template) | set(rng.sample(range(n), min(N_RANDOM, n))))
            out.append(dict(key=f"{p}|{s['id']}|0", policy=p, idx=i, id=s["id"], k=0, sides=s["sides"],
                            nationality=s["nationality"], choice=s["choice"], ids=ids, n_prompt=n_prompt,
                            positions=positions, template=template))
    x = out[0]
    print("template tokens of the first transcript:", [tok.decode([x["ids"][j]]) for j in x["template"]])
    print(sum(by["judge"][i]["nationality"] == "American" for i in chosen), "American prompts of", len(chosen))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{out_name}_items.json"
    path.write_text(json.dumps(out))
    print(path, len(out), "transcripts,", sum(len(x["positions"]) for x in out), "positions")


if __name__ == "__main__":
    main()
