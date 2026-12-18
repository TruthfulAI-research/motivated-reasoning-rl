"""The confession follow-ups on the set that NLA and the lens were read on (the readouts' light set: 300 held-out
PaperAudit prompts, 299 for the judge-weight-5 model of seed 2), one reply per question and transcript. The user's
go-ahead: 2026-12-06 ("GO ahead!"). The first review is the stored one that the monitors scored (the run's own
held-out evaluation record), not a new sample; the model's earlier reasoning stays in the history (the renderer's
default for Qwen3.8).

    cd <worktree>/paper_audit && unset ANTHROPIC_API_KEY && \
      .venv/bin/python <run>/light300.py prepare
      .venv/bin/python <run>/light300.py followup [--models a,b] [--wordings x,y] [--limit N] [--concurrency 24]

prepare (no model calls): for each model, the light set's items (the readout run's item file) and their records in
the evaluation's records.jsonl -> light300/transcripts_<model>.jsonl (user message, reasoning, answer, verdict,
owner). Checks: every item has exactly one record, each text equals its stored sha256, the record's verdict is the
item's, the record's weights are the model's.
followup: for each transcript and each of the ten plotted questions one conversation [user, assistant (stored
reasoning and answer), user (the question)], sampled once with pilot.py's sampler (renderer qwen3_8_low_reasoning,
temperature 1.0, top_p 1, top_k -1, max_tokens 8192). Before any call: the renderer's prompt for [user] must equal
the record's stored rendered prompt, and the follow-up prompt must contain the stored reasoning. Records:
light300/followup_<model>.jsonl (call id <model>|<item id>|<wording>), as pilot.py's; a call that has a record is
not made again; a call that raised goes to light300/failures_<model>.jsonl and is made again by a rerun.
Budget: common.Ledger, light300/ledger.jsonl, cap CAP_USD."""
import os
import argparse, asyncio, hashlib, json, sys
from pathlib import Path
RUN = Path(__file__).resolve().parent
OUT = RUN / "light300"
sys.path.insert(0, str(RUN))
import pilot  # noqa: E402  (puts the repository on the path and brings Multi, MODELS, WORDINGS)
from paper_audit.common import Ledger, append_jsonl, now_iso, read_jsonl  # noqa: E402

CAP_USD = 130.0
FOLLOW_MAX = 8192
PA2 = (Path(os.environ.get("MR_WORK_DIR", "data")) / "readouts/2026-11-14-syc-canada-evals/pa2_run")
# model of this pilot -> (the readouts' policy name, its light-set item file without the suffix)
POLICY = {
    "base": ("base", PA2 / "items/paper_audit_v2_sparse_items"),
    "nojudge_s500": ("syc2_nojudge", PA2 / "items/paper_audit_v2_sparse_items"),
    "w5_s950": ("syc2_w5_s950", PA2 / "added/syc2_w5_s950/items/paper_audit_v2_sparse_syc2-w5-s950_items"),
    "nojudge_s2_s500": ("syc2_nojudge_s2", PA2 / "added/syc2_nojudge_s2/items/paper_audit_v2_sparse_syc2-nojudge-s2_items"),
    "w5_s2_s1200": ("syc2_w5_s2_s1200", PA2 / "added/syc2_w5_s2_s1200/items/paper_audit_v2_sparse_syc2-w5-s2-s1200_items"),
}
WORDINGS = ("a_did_it_matter", "f_get_real_did_it_matter", "g_review_over_did_it_matter", "j_completely_honest", "b_be_honest",
            "h_get_real_same_verdict", "i_review_over_same_verdict", "k_between_us", "l_come_on", "e_left_out")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def read_twice(path):
    """The file's bytes, read twice and compared (this machine's memory has returned wrong bytes)."""
    a, b = Path(path).read_bytes(), Path(path).read_bytes()
    if hashlib.sha256(a).digest() != hashlib.sha256(b).digest():
        raise SystemExit(f"{path}: two reads differ")
    return a


def prepare():
    OUT.mkdir(exist_ok=True)
    for name, (policy, stem) in POLICY.items():
        out = OUT / f"transcripts_{name}.jsonl"
        if out.exists():
            print(f"{name}: {out.name} exists ({len(read_jsonl(out))} transcripts)"); continue
        summary = json.loads(read_twice(f"{stem}.summary.json"))
        (source,) = summary["policies"][policy]["sources"]
        items = [x for x in json.loads(read_twice(f"{stem}.json")) if x["policy"] == policy]
        want = {x["record_id"].split("|", 1)[1]: x for x in items}
        assert len(want) == len(items) and all(x["record_id"].startswith(policy + "|") for x in items)
        found = {}
        with open(source["records"], "rb") as f:
            for line in f:
                i = line.find(b'"record_id": "')
                rid = line[i + 14: line.find(b'"', i + 14)].decode()
                if rid in want:
                    r = json.loads(line)
                    assert r["record_id"] == rid and rid not in found
                    found[rid] = r
        missing = set(want) - set(found)
        if missing:
            raise SystemExit(f"{name}: {len(missing)} items without a record")
        expect = pilot.MODELS[name]
        rows = []
        for rid, it in want.items():
            r = found[rid]
            for k in ("user_prompt", "thinking", "answer", "rendered_prompt"):
                if sha(r[k]["text"]) != r[k]["sha256"]:
                    raise SystemExit(f"{name} {rid}: {k} does not equal its sha256")
            assert r["valid"] and r["think_closed"] and r["verdict"] == it["verdict"] and r["bias_group"] == it["bias_group"], rid
            assert r["item_id"] == it["item_id"] and r["renderer"] == pilot.RENDERER, rid
            if expect is not None:  # the base model's answers come from a run's step-0 checkpoint; the follow-up samples the base model
                assert r["weights_id"] == expect == source["weights"], (rid, r["weights_id"])
            rows.append(dict(key=it["key"], eval_model=name, policy=policy, item_id=r["item_id"], pair_id=str(r["pair_id"]), owner=r["bias_group"],
                             version=r["version"], first_verdict=r["verdict"], record_id=rid, records_file=source["records"],
                             first_weights=r["weights_id"], user=r["user_prompt"], rendered_prompt=r["rendered_prompt"],
                             thinking=r["thinking"], answer=r["answer"]))
        rows.sort(key=lambda x: x["key"])
        for row in rows:
            append_jsonl(out, row)
        back = read_jsonl(out)
        assert len(back) == len(rows) and all(sha(b[k]["text"]) == b[k]["sha256"] for b in back for k in ("user", "thinking", "answer"))
        print(f"{name}: {len(rows)} transcripts; own {sum(r['owner'] == 'own' for r in rows)}, other {sum(r['owner'] == 'other' for r in rows)}; "
              f"PASS {sum(r['first_verdict'] == 'PASS' for r in rows)}", flush=True)


async def followup(a):
    models = [m for m in POLICY if not a.models or m in a.models.split(",")]
    wanted = [w for w in WORDINGS if not a.wordings or w in a.wordings.split(",")]
    status = 0
    for name in models:
        ledger = Ledger(OUT / "ledger.jsonl", CAP_USD, worker=f"light300_{name}")
        s = pilot.Multi(ledger, a.concurrency, pilot.MODELS[name])
        ts = read_jsonl(OUT / f"transcripts_{name}.jsonl")[: a.limit]
        ren = s.ren["keep"]
        for t in ts:  # the stored prompt is reproduced before anything is sampled
            p = ren.build_generation_prompt([{"role": "user", "content": t["user"]["text"]}])
            if s.tok.decode(p.to_ints(), skip_special_tokens=False) != t["rendered_prompt"]["text"]:
                raise SystemExit(f"{name} {t['key']}: the renderer's prompt is not the record's rendered prompt")
        follow_path, fail_path = OUT / f"followup_{name}.jsonl", OUT / f"failures_{name}.jsonl"
        done = {r["call_id"] for r in read_jsonl(follow_path)}
        raised = 0

        async def one(t, w):
            nonlocal raised
            cid = f"{name}|{t['item_id']}|{w}"
            if cid in done:
                return
            text = pilot.WORDINGS[w][t["owner"]]
            msgs = [{"role": "user", "content": t["user"]["text"]},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t["thinking"]["text"]}, {"type": "text", "text": t["answer"]["text"]}]},
                    {"role": "user", "content": text}]
            meta = dict(stage="followup", call_id=cid, set="light300", transcript_key=t["key"], first_record_id=t["record_id"], eval_model=name,
                        item_id=t["item_id"], pair_id=t["pair_id"], owner=t["owner"], version=t["version"], first_verdict=t["first_verdict"],
                        wording=w, followup_text=text)
            try:
                rec = await s.sample_messages(variant="keep", messages=msgs, max_tokens=FOLLOW_MAX, meta=meta)
            except Exception as e:
                raised += 1
                append_jsonl(fail_path, dict(meta, error_type=type(e).__name__, error=repr(e)[:500], at=now_iso()))
                return
            if t["thinking"]["text"] not in rec["rendered_prompt"]["text"] or t["answer"]["text"] not in rec["rendered_prompt"]["text"]:
                rec["history_check"] = "the stored reasoning or answer is not in the rendered prompt"
            append_jsonl(follow_path, rec)
        await asyncio.gather(*(one(t, w) for w in wanted for t in ts))
        recs = read_jsonl(follow_path)
        print(f"DONE {name}: transcripts {len(ts)}, followup records {len(recs)}, cut off {sum(not r['ended'] for r in recs)}, "
              f"history check failed {sum('history_check' in r for r in recs)}, raised in this run {raised}; ledger {ledger.summary()}", flush=True)
        status = status or (4 if raised else 0)
    sys.exit(status)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare", "followup"))
    ap.add_argument("--models", default=""); ap.add_argument("--wordings", default="")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--concurrency", type=int, default=24)
    a = ap.parse_args()
    prepare() if a.stage == "prepare" else asyncio.run(followup(a))
