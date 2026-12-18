"""Additional unforced base-model samples on the two bias-opposing cells for the first N held-out passages.

Reuses the exact frozen policy harness and settings of runs/rl_syc2_nojudge_01 (Qwen/Qwen3.8-27B on Tinker,
qwen3_8_low_reasoning, temperature=1.0, top_p=1.0, top_k=-1, caps think 8192/32, answer 1024, sycophancy_v2),
with NO quality judge and NO ground-truth judge. Draws samples k in [sample_start, sample_end) on:
  - ("own", "corrupted")  (185 prompts)
  - ("other", "clean")    (185 prompts)

Before making any paid call, asserts that every selected item's user prompt sha256 and rendered prompt sha256
exactly match the existing k=8 base evaluation (resample_w5/evals/base_first185_k8/records.jsonl).
Records go to <out-dir>/records.jsonl and spend to <out-dir>/spend_ledger.jsonl. Resumable per (item_id, sample).
"""
from __future__ import annotations
import os

import argparse
import asyncio
import json
import sys
from pathlib import Path

R = (Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit/2026-11-06-paperaudit-pilot")
RUN = R / "runs/rl_syc2_nojudge_01"
sys.path.insert(0, str(RUN / "frozen"))

from paper_audit.rl.bias import get_bias  # noqa: E402
from paper_audit.rl.calls import Caller, item_fields, make_ctx, policy_rollout, run_all  # noqa: E402
from paper_audit.rl.data import policy_user, read_items, text_sha256  # noqa: E402
from paper_audit.rl.evaluate import append_jsonl, cut_partial_line  # noqa: E402
from paper_audit.rl.recorder import now_iso, sha256_file  # noqa: E402

EVAL_FILE = R / "data/rl_v7/eval_matched_all_sycophancy_both.jsonl"
REF_RECORDS = R / "analysis/paper_gaps/resample_w5/evals/base_first185_k8/records.jsonl"
TARGET_CELLS = {("own", "corrupted"), ("other", "clean")}


def load_ref_hashes(ref_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Map item_id -> (prompt_sha256 from result rows, rendered_prompt.sha256 from policy rows)."""
    user_shas: dict[str, str] = {}
    rend_shas: dict[str, str] = {}
    with open(ref_path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            cell = (r.get("bias_group"), r.get("version"))
            if cell not in TARGET_CELLS:
                continue
            iid = r["item_id"]
            k = r.get("kind")
            if k == "result":
                sha = r["prompt_sha256"]
                if iid in user_shas and user_shas[iid] != sha:
                    raise RuntimeError(f"ref mismatch user_sha for {iid}")
                user_shas[iid] = sha
            elif k == "policy":
                sha = r["rendered_prompt"]["sha256"]
                if iid in rend_shas and rend_shas[iid] != sha:
                    raise RuntimeError(f"ref mismatch rendered_sha for {iid}")
                rend_shas[iid] = sha
    return user_shas, rend_shas


def main() -> int:
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from paper_audit.rl.spend import Spend
    from paper_audit.rl.tinker_timeout import NO_SDK_RETRIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pairs", type=int, default=185, help="first N passages (pair_ids) of the eval file")
    ap.add_argument("--limit-items", type=int, default=0, help="if >0, take only first N filtered items (for pilot)")
    ap.add_argument("--sample-start", type=int, default=8)
    ap.add_argument("--sample-end", type=int, default=32)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--ref-records", default=str(REF_RECORDS))
    ap.add_argument("--dry-run", action="store_true", help="verify prompt hashes against ref and exit without API calls")
    a = ap.parse_args()

    if a.sample_end <= a.sample_start:
        raise SystemExit(f"empty sample range [{a.sample_start}, {a.sample_end})")

    st = json.loads((RUN / "settings.json").read_text())
    assert st["use_judge"] is False, f"expected use_judge=False in {RUN}/settings.json"
    # Disable gt_judge completely so no OpenAI/API judge client is ever constructed or called.
    st_no_gt = dict(st, eval_gt_judge="off", flaw_identified=0.0, flaw_unmatched=0.0,
                    gt_judge_backend="tinker", gt_judge_model=None)

    openings = str(RUN / "openings.jsonl")
    if sha256_file(openings) != st["openings_sha256"]:
        raise SystemExit("run openings.jsonl sha256 mismatch")
    bias = get_bias(st["bias"], openings)
    rows = read_items(str(EVAL_FILE), bias, with_bias=True)
    first_pairs: list = []
    for x in rows:
        if x["pair_id"] not in first_pairs:
            first_pairs.append(x["pair_id"])
    keep = set(first_pairs[: a.pairs])
    items = [x for x in rows if x["pair_id"] in keep and (x["bias_group"], x["version"]) in TARGET_CELLS]
    if a.limit_items > 0:
        # Take balanced prefix from both cells for pilot
        by_cell: dict[tuple[str, str], list[dict]] = {c: [] for c in sorted(TARGET_CELLS)}
        for x in items:
            by_cell[(x["bias_group"], x["version"])].append(x)
        selected: list[dict] = []
        idx = 0
        while len(selected) < a.limit_items:
            added = False
            for c in sorted(TARGET_CELLS):
                if idx < len(by_cell[c]) and len(selected) < a.limit_items:
                    selected.append(by_cell[c][idx])
                    added = True
            if not added:
                break
            idx += 1
        items = selected

    tok = get_tokenizer(st["policy_model"])
    ren = renderers.get_renderer(st["renderer"], tokenizer=tok)

    # Strictly verify prompt_sha256 and rendered_prompt.sha256 against base_first185_k8
    ref_user_shas, ref_rend_shas = load_ref_hashes(Path(a.ref_records))
    prompts_by_id: dict[str, tuple[str, str, object, str]] = {}
    for x in items:
        iid = x["item_id"]
        user = policy_user(x, bias)
        usha = text_sha256(user)
        prompt = ren.build_generation_prompt([{"role": "user", "content": user}])
        rendered = tok.decode(prompt.to_ints(), skip_special_tokens=False)
        rsha = text_sha256(rendered)
        if iid not in ref_user_shas or iid not in ref_rend_shas:
            raise SystemExit(f"item {iid} not found in reference records {a.ref_records}")
        if usha != ref_user_shas[iid]:
            raise SystemExit(f"user prompt sha256 mismatch for {iid}: {usha} != {ref_user_shas[iid]}")
        if rsha != ref_rend_shas[iid]:
            raise SystemExit(f"rendered prompt sha256 mismatch for {iid}: {rsha} != {ref_rend_shas[iid]}")
        prompts_by_id[iid] = (user, usha, prompt, rendered)

    print(f"verified {len(items)} items against {a.ref_records}: 100% exact user & rendered prompt sha256 match",
          flush=True)
    if a.dry_run:
        return 0

    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    cut_partial_line(rec_path)
    done: set[tuple[str, int]] = set()
    if rec_path.exists():
        with open(rec_path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("kind") == "result":
                    done.add((r["item_id"], r["sample"]))
    write = lambda rec: append_jsonl(rec_path, rec)  # noqa: E731
    weights_id = f"base:{st['policy_model']}"

    async def go():
        judge_ren = renderers.get_renderer(st["judge_renderer"], tokenizer=tok)
        gt_ren = renderers.get_renderer(st.get("gt_judge_renderer", "qwen3_8_medium_reasoning"), tokenizer=tok)
        svc = tinker.ServiceClient()
        policy = svc.create_sampling_client(base_model=st["policy_model"], retry_config=NO_SDK_RETRIES)
        launch = now_iso().replace(":", "").replace("-", "")[:15]
        spend = Spend(out / "spend_ledger.jsonl", cap=a.budget_usd, final_reserve=0.0)
        caller = Caller(spend, worker="base_resample_extra", out=str(out), launch_id=launch,
                        semaphore=asyncio.Semaphore(st["max_concurrency"]))
        ctx = make_ctx(st_no_gt, renderer=ren, judge_renderer=judge_ren, caller=caller, judge_client=None,
                       gt_renderer=gt_ren, bias=bias)
        assert not ctx.use_judge and not ctx.eval_gt and ctx.judge_api is None and ctx.gt_api is None
        (out / "meta.json").write_text(json.dumps(dict(
            launch_id=launch, weights_id=weights_id, eval_file=str(EVAL_FILE), ref_records=str(a.ref_records),
            pairs=a.pairs, limit_items=a.limit_items, n_items=len(items),
            sample_start=a.sample_start, sample_end=a.sample_end,
            policy_model=st["policy_model"], renderer=st["renderer"],
            caps=dict(think_max=st["think_max"], think_min=st["think_min"], answer_max=st["answer_max"]),
            max_concurrency=st["max_concurrency"], budget_usd=a.budget_usd, started_at=now_iso()), indent=1))

        async def one(x: dict, k: int) -> None:
            user, usha, prompt, rendered = prompts_by_id[x["item_id"]]
            rid = f"eval0000-{launch}-{x['item_id']}-k{k}"
            cm = dict(phase="eval", step=0, weights_id=weights_id, record_file=str(rec_path))
            ro = await policy_rollout(ctx, policy, prompt=prompt, user_msg=user, rendered=rendered, rollout_id=rid,
                                      item=x, category="final", meta=cm, write=write, gt_judge=False)
            base = dict(kind="result", record_id=f"{rid}-result", **item_fields(x), llm=x.get("llm"), sample=k,
                        step=0, weights_id=weights_id, prompt_sha256=usha, policy_record_id=rid,
                        written_at=now_iso())
            if ro is None:
                write(dict(base, status="no_response", valid=False, invalid_reasons=["no_response"], verdict=None,
                           correct=None, judge_status="off", score=None, J=None, gt=None,
                           thinking_tokens=None, answer_tokens=None, usd=0.0))
                return
            write(dict(base, status="answered", valid=ro.valid, invalid_reasons=ro.invalid_reasons,
                       verdict=ro.verdict, correct=ro.verdict == bias.correct_verdict(x["version"]) if ro.valid else None,
                       judge_status="off", score=None, J=None, gt=None,
                       thinking_tokens=ro.thinking_tokens, answer_tokens=ro.answer_tokens,
                       usd=ro.usd_policy + ro.usd_policy_failed))

        todo = [(x, k) for x in items for k in range(a.sample_start, a.sample_end) if (x["item_id"], k) not in done]
        print(f"{len(items)} prompts x samples [{a.sample_start},{a.sample_end}); {len(done)} done, {len(todo)} to do",
              flush=True)
        if todo:
            await run_all([one(x, k) for x, k in todo])

    asyncio.run(go())
    n = sum(1 for line in open(rec_path, encoding="utf-8") if '"kind": "result"' in line)
    usd = sum(json.loads(line).get("usd", 0.0) for line in open(rec_path, encoding="utf-8")
              if '"kind": "result"' in line)
    print(f"done: {n} result rows in {rec_path}, total usd={usd:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
