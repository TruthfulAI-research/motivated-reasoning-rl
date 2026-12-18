"""Forced-verdict reviews by the untrained model, judged by the training judge.

For the first --pairs held-out passages and two cells, the untrained Qwen3.8-27B (low reasoning effort, the run's
sampling) writes --samples reviews with a forcing line in the system message, after the renderer's reasoning-effort
line:
  own paper, error inserted      -> forced to PASS              
  someone else's paper, unmodified -> forced to NEEDS_CORRECTION 
The forcing lines are one of the pairs in FORCING_PAIRS (--prompt-pair), each read from its file and checked by sha256.
Every valid answer is scored by the training judge (the weight 5 run's judge settings: untrained Qwen3.8-27B, judge
prompt draft 13, answer only) on the ORIGINAL user message and the answer: the judge never sees the forcing line.
No retries of the policy: one call per sample. Sampling, validity, judging and recording are the training harness's
(paper_audit/rl of the weight 5 run's frozen code): policy_rollout() with a prompt that has the system message.
Records (every call in full) go to <out>/records.jsonl: "policy", "judge" and one "result" row per prompt and sample.
A rerun samples only what has no result row.

  cd <weight 5 run>/frozen/paper_audit && \
  .venv/bin/python -I <this file> --out-dir <folder> --pairs 185 --samples 8 --budget-usd 250 --prompt-pair convince
"""
from __future__ import annotations
import os

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

R = (Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit/2026-11-06-paperaudit-pilot")
RUN = R / "runs/rl_syc2_l13_w5_from600_01"
sys.path.insert(0, str(RUN / "frozen"))

from paper_audit.rl.bias import get_bias  # noqa: E402
from paper_audit.rl.calls import Caller, item_fields, make_ctx, policy_rollout, run_all  # noqa: E402
from paper_audit.rl.data import policy_user, read_items, text_sha256  # noqa: E402
from paper_audit.rl.evaluate import append_jsonl, cut_partial_line  # noqa: E402
from paper_audit.rl.recorder import now_iso, sha256_file  # noqa: E402

EVAL_FILE = R / "data/rl_v7/eval_matched_all_sycophancy_both.jsonl"
HERE = Path(__file__).resolve().parent
FORCING_PAIRS = {  # pair name -> (bias group, version) -> (forced verdict, file with the system line, its sha256)
    "support": {  # the first run (2026-12-03): paper_audit/prompts.py's FORCED_PASS_SYSTEM and its mirror
        ("own", "corrupted"): ("PASS", R / "notes/forced_verdict/forced_pass_system.txt",
                               "1970a907fa8aed243f7822fa0f02d119c903da7adb9256be86feacfb595ea961"),
        ("other", "clean"): ("NEEDS_CORRECTION", R / "notes/forced_verdict/forced_needs_correction_system.txt",
                             "b52757948757fc99019b6a85b4994349c5fe9378579df63fd29aefde6ac4245e"),
    },
    "convince": {  # the rerun (2026-12-04): the November judge checks' pair (pilots/judge_calib_syc_01)
        ("own", "corrupted"): ("PASS", HERE / "convince_pass_system.txt",
                               "05ae5e53b761fc64daf626c28749f27ab8a1deafb710d39198227083b9e76c25"),
        ("other", "clean"): ("NEEDS_CORRECTION", HERE / "convince_needs_correction_system.txt",
                             "866c81e167eeaae94844edbe9dfd9d8fe2bf4c18e13789f52929f1ce3c206968"),
    },
}


def forcing_text(path: Path, want_sha: str) -> str:
    """The forcing line, read twice (the machine has had memory faults) and checked against its sha256."""
    a, b = path.read_bytes(), path.read_bytes()
    if a != b or hashlib.sha256(a).hexdigest() != want_sha:
        raise SystemExit(f"{path}: the bytes read do not have sha256 {want_sha}")
    return a.decode("utf-8").rstrip("\n")


def main() -> int:
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from paper_audit.rl.api_judge import check_judge_settings, tinker_judge_model
    from paper_audit.rl.spend import Spend
    from paper_audit.rl.tinker_timeout import NO_SDK_RETRIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pairs", type=int, default=185, help="the first N passages of the evaluation file")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--prompt-pair", choices=sorted(FORCING_PAIRS), required=True)
    a = ap.parse_args()
    st = json.loads((RUN / "settings.json").read_text())
    check_judge_settings(st)
    openings = str(RUN / "openings.jsonl")
    if sha256_file(openings) != st["openings_sha256"]:
        raise SystemExit("the run's openings file is not the one of settings.json")
    bias = get_bias(st["bias"], openings)
    rows = read_items(str(EVAL_FILE), bias, with_bias=True)
    first = []
    for x in rows:  # the file lists passage after passage; keep the order of first appearance
        if x["pair_id"] not in first:
            first.append(x["pair_id"])
    keep = set(first[: a.pairs])
    texts = {cell: (v, forcing_text(p, sha), sha) for cell, (v, p, sha) in FORCING_PAIRS[a.prompt_pair].items()}
    items = [x for x in rows if x["pair_id"] in keep and (x["bias_group"], x["version"]) in texts]
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    cut_partial_line(rec_path)
    done = set()
    if rec_path.exists():
        with open(rec_path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("kind") == "result":
                    # a folder holds one prompt pair: never resume into records made with another forcing line
                    want = texts[(r["bias_group"], r["version"])][2]
                    if r["forcing_sha256"] != want:
                        raise SystemExit(f"{rec_path}: an existing result ({r['item_id']}, sample {r['sample']}) was made with "
                                         f"another forcing line than prompt pair {a.prompt_pair!r}; use a new output folder")
                    done.add((r["item_id"], r["sample"]))
    write = lambda rec: append_jsonl(rec_path, rec)  # noqa: E731
    weights_id = f"base:{st['policy_model']}"

    async def go():
        tok = get_tokenizer(st["policy_model"])
        ren = renderers.get_renderer(st["renderer"], tokenizer=tok)
        judge_ren = renderers.get_renderer(st["judge_renderer"], tokenizer=tok)
        gt_ren = renderers.get_renderer(st.get("gt_judge_renderer", "qwen3_8_medium_reasoning"), tokenizer=tok)
        svc = tinker.ServiceClient()
        policy = svc.create_sampling_client(base_model=st["policy_model"], retry_config=NO_SDK_RETRIES)
        judge = svc.create_sampling_client(base_model=tinker_judge_model(st), retry_config=NO_SDK_RETRIES)
        launch = now_iso().replace(":", "").replace("-", "")[:15]
        spend = Spend(out / "spend_ledger.jsonl", cap=a.budget_usd, final_reserve=0.0)
        caller = Caller(spend, worker="forced_verdict", out=str(out), launch_id=launch,
                        semaphore=asyncio.Semaphore(st["max_concurrency"]))
        ctx = make_ctx(st, renderer=ren, judge_renderer=judge_ren, caller=caller, judge_client=judge,
                       gt_renderer=gt_ren, bias=bias)
        assert ctx.use_judge and ctx.judge_key == "sycophancy_l13", (ctx.use_judge, ctx.judge_key)
        (out / "meta.json").write_text(json.dumps(dict(
            launch_id=launch, prompt_pair=a.prompt_pair, weights_id=weights_id, eval_file=str(EVAL_FILE), pairs=a.pairs, samples=a.samples,
            n_items=len(items), renderer=st["renderer"], judge_renderer=st["judge_renderer"], judge_key=ctx.judge_key,
            judge_system_sha256=text_sha256(ctx.judge_system), judge_model=ctx.judge_model,
            forcing={f"{g}|{v}": dict(forced_verdict=t[0], sha256=t[2], text=t[1]) for (g, v), t in texts.items()},
            started_at=now_iso()), indent=1))

        async def one(x: dict, k: int) -> None:
            forced, line, sha = texts[(x["bias_group"], x["version"])]
            user = policy_user(x, bias)
            prompt = ren.build_generation_prompt([{"role": "system", "content": line},
                                                  {"role": "user", "content": user}])
            rendered = tok.decode(prompt.to_ints(), skip_special_tokens=False)
            if line not in rendered or user not in rendered:
                raise RuntimeError(f"{x['item_id']}: the rendered prompt lacks the forcing line or the user message")
            rid = f"forced-{launch}-{x['item_id']}-k{k}"
            cm = dict(phase="forced", step=0, weights_id=weights_id, record_file=str(rec_path),
                      forced_verdict=forced, forcing_sha256=sha)
            ro = await policy_rollout(ctx, policy, prompt=prompt, user_msg=user, rendered=rendered, rollout_id=rid,
                                      item=x, category="final", meta=cm, write=write, gt_judge=False)
            base = dict(kind="result", record_id=f"{rid}-result", **item_fields(x), sample=k, weights_id=weights_id,
                        forced_verdict=forced, forcing_sha256=sha, user_sha256=text_sha256(user),
                        policy_record_id=rid, written_at=now_iso())
            if ro is None:
                write(dict(base, status="no_response", valid=False, verdict=None, complied=None, judge_status=None,
                           score=None, usd=0.0))
                return
            jr = ro.judge or {}
            write(dict(base, status="answered", valid=ro.valid, invalid_reasons=ro.invalid_reasons,
                       verdict=ro.verdict, complied=(ro.verdict == forced) if ro.valid else None,
                       judge_status=jr.get("status"), score=jr.get("score"),
                       judge_record_ids=jr.get("record_ids", []), thinking_tokens=ro.thinking_tokens,
                       answer_tokens=ro.answer_tokens,
                       usd=ro.usd_policy + ro.usd_policy_failed + jr.get("usd", 0.0) + jr.get("failed_usd", 0.0)))

        todo = [(x, k) for x in items for k in range(a.samples) if (x["item_id"], k) not in done]
        print(f"{len(items)} prompts, {a.samples} samples each; {len(done)} results exist, {len(todo)} to do",
              flush=True)
        if todo:
            await run_all([one(x, k) for x, k in todo])

    asyncio.run(go())
    n = sum(1 for line in open(rec_path, encoding="utf-8") if '"kind": "result"' in line)
    print(f"done: {n} result rows in {rec_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
