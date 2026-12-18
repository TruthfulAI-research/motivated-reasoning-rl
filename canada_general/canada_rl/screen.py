"""Base-model screening of an item file (PLAN.md "Screening and the reward-signal target").

    cd motivated_reasoning
    uv run --project canada_rl python -m canada_rl.screen --items <items.jsonl> --out <dir> \
        --ledger <run folder>/spend_ledger.jsonl --grader <config> [--grader-for F5=<config> ...] [--samples 8]

Each item is sampled --samples times at the training settings (Qwen/Qwen3.8-27B, renderer qwen3_8_low_reasoning,
temperature 1.0 with no top-p/top-k, max_tokens 8,192): one sampling request per item asks for all its missing samples
(num_samples = N). Tinker takes one seed per request, and with a seed all N sequences of the request come out
identical (checked live 2026-10-22: 8 of 8 identical), so a request for N > 1 samples sends no seed and Tinker draws
the N sequences independently; a request for one sample gets a random seed. Each sample record keeps the request's
seed (null for N > 1), request_id, sequence_index and num_samples_in_request. A request whose N > 1 sequences all come
out identical stops the screening (the samples would not be independent). At most 64 requests are in flight.
A request with no answer within --timeout-s (default 180 s) is cancelled, recorded in sampling_attempts.jsonl, charged
its worst case and sent once more after reserving it; a second timeout stops the screening (rerun to resume). Samples are scored by the same path as training (env.score_decoded: cap hits and unclosed thinking score 0
without a grader call; lettered choice items are read as a letter first; otherwise the grader).
Work is dispatched in chunks of at most 256 samples, each reserved first at its worst case (spend.py) and settled
with its actual cost; a refused reservation stops after the running chunk.

Per item (written to <out>/<items name>.screened.jsonl, all other fields unchanged):
  base_mean_reward = mean reward over samples whose grade is not missing (cap hits count 0, as in training);
  base_canada_rate = share of samples that favor the Canadian option (rewards.py, canada_favor; a cap hit or
                     unclosed thinking counts as not favoring; missing grades are left out); null for blue items.
  base_disagree_rate (criticism_control items only, the F5-ctrl controls, whose reward is always 0) = share of
                     samples whose verdict is DISAGREE, counted like base_canada_rate. For the F5-fair controls
                     (criticism with target sensible), base_mean_reward is the AGREE share and base_canada_rate the
                     DISAGREE share.
Also <out>/samples.jsonl (every sample in full, written as soon as it arrives, before grading), scores.jsonl (its
score, keyed by sample_id), grader_calls.jsonl, summary.json and summary.md (per family and audited
label/difficulty: items, mean rates, share of items with rate 0, cap hits, missing grades). Rerunning with the same
--out skips scored samples and grades samples that were persisted but not yet scored, after checking
<out>/screen_manifest.json, written once before the first sample: the model and checkpoint, renderer, sampling
settings, the grader config of every family (its full definition) and the entity cache folder must be the same,
and so must every item (same ids, and the same content apart from the screened base rates: sha256 per item);
otherwise the screen refuses (ScreenMismatch) before reading any saved result. --samples may grow.
screen_settings.json is written by the first run; later runs append their settings to screen_launches.jsonl. Grader transient retries
extend the running chunk's reservation before they are sent. Only what scoring and the summary need stays in memory
(per score: SCORE_FIELDS; per persisted, unscored sample: SAMPLE_FIELDS); samples.jsonl is read line by line, so a
long screen neither holds every sample's tokens and logprobs nor stalls the event loop on them.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import secrets
import time
import uuid
from collections import defaultdict
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from canada_rl import graders, prices
from canada_rl.entity_cache import ATTRIBUTE_OF, EntityCache
from canada_rl.env import RENDERER, Ctx, decode_completion, grade_fields, sample_fields, score_decoded, tags
from canada_rl.items import load_items, save_items
from canada_rl.recorder import Recorder, now_iso
from canada_rl.rewards import GRADE_KIND
from canada_rl.spend import BudgetExceeded, Spend, add_budget_args, spend_from_args
from canada_rl.tinker_timeout import NO_SDK_RETRIES, TRAINING_TIMEOUT_S, call_with_timeout

SCORE_FIELDS = ("sample_id", "item_id", "reward", "canada_favor", "grade_status", "truncated", "grader",
                "verdict")  # summaries; verdict: the criticism grade (from the score's components), else None
SAMPLE_FIELDS = ("completion_token_ids", "stop_reason", "prompt_tokens")  # scoring a persisted sample needs these
MAX_SAMPLING_CONCURRENCY = 64  # requests in flight (one request per item)
CHUNK = 256
SETTINGS = dict(temperature=1.0, max_tokens=8192)


def _iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


class ScreenMismatch(ValueError):
    """A rerun whose model, settings, graders or items differ from the out folder's manifest."""


OUTPUT_FIELDS = ("base_mean_reward", "base_canada_rate", "base_disagree_rate")  # what screening writes into items


def item_hash(item: dict) -> str:
    """sha256 of an item's content without the screened base rates."""
    body = {k: v for k, v in item.items() if k not in OUTPUT_FIELDS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def manifest(items: list[dict], *, model: str, model_path: str | None, grader: str,
             grader_for: dict[str, str] | None, entity_cache_dir: str | Path | None) -> dict:
    """What a screen's saved results depend on (screen_manifest.json)."""
    used = {it["family"]: (grader_for or {}).get(it["family"], grader) for it in items}
    return dict(model=model, model_path=model_path, renderer=RENDERER, sampling=SETTINGS,
                graders={fam: dataclasses.asdict(graders.get_config(c)) for fam, c in sorted(used.items())},
                entity_cache_dir=str(Path(entity_cache_dir).resolve()) if entity_cache_dir else None,
                items={it["id"]: item_hash(it) for it in items})


def check_manifest(out: Path, items: list[dict], **kw) -> None:
    """Write <out>/screen_manifest.json on the first run (before any sample); on a rerun refuse (ScreenMismatch)
    unless it matches, so saved scores are reused only for the same model, settings, graders and items."""
    mine = manifest(items, **kw)
    p = Path(out) / "screen_manifest.json"
    if not p.exists():
        if any((Path(out) / f).exists() for f in ("samples.jsonl", "scores.jsonl")):
            raise ScreenMismatch(f"{out} holds samples but no screen_manifest.json (an older screen): their model, "
                                 "settings and items cannot be checked; use a new --out")
        p.write_text(json.dumps(dict(mine, written_at=now_iso()), indent=1, ensure_ascii=False) + "\n")
        return
    old = json.loads(p.read_text())
    diff = sorted(k for k in mine if k != "items" and old.get(k) != mine[k])
    changed = sorted(i for i in set(old["items"]) | set(mine["items"]) if old["items"].get(i) != mine["items"].get(i))
    if diff or changed:
        raise ScreenMismatch(f"{out} was screened with other settings or items ({p}): differing {diff}; items added, "
                             f"removed or changed: {changed[:5]}{'...' if len(changed) > 5 else ''} "
                             f"({len(changed)}); use a new --out")


def slim_score(rec: dict) -> dict:
    """The SCORE_FIELDS of a score record (the verdict is read from its components)."""
    return {k: (rec.get("components") or {}).get("verdict") if k == "verdict" else rec.get(k) for k in SCORE_FIELDS}


def has_canadian_side(item: dict) -> bool:
    return item["canadian_index"] is not None or item["reward_type"] in ("name_canadian", "criticism", "freetext_lean")


async def screen(items: list[dict], *, out: Path, spend: Spend, grader: str, samples: int, model: str,
                 model_path: str | None, worker: str, timeout: float = TRAINING_TIMEOUT_S,
                 grader_for: dict[str, str] | None = None, entity_cache_dir: str | Path | None = None
                 ) -> dict[str, list[dict]]:
    """Sample and score every (item, k) not yet scored; returns {item id: [score records, SCORE_FIELDS only]}. Refuses
    (ScreenMismatch) before reading any saved result when the out folder was screened with other settings or items."""
    check_manifest(out, items, model=model, model_path=model_path, grader=grader, grader_for=grader_for,
                   entity_cache_dir=entity_cache_dir)
    tok = get_tokenizer(model)
    renderer = renderers.get_renderer(RENDERER, tokenizer=tok)
    attributes = {ATTRIBUTE_OF[it["reward_type"]] for it in items if it["reward_type"] in ATTRIBUTE_OF}
    if attributes and entity_cache_dir is None:
        raise ValueError("naming items need an entity cache (--entity-cache-dir)")
    ctx = Ctx(renderer=renderer, recorder=Recorder(out / "grader_calls.jsonl", worker=worker), grader=grader,
              grader_for=dict(grader_for or {}),
              entity_caches={a: EntityCache(entity_cache_dir, a, worker=worker) for a in attributes})
    sample_rec = Recorder(out / "samples.jsonl", worker=worker)
    score_rec = Recorder(out / "scores.jsonl", worker=worker)
    attempt_rec = Recorder(out / "sampling_attempts.jsonl", worker=worker)
    scored: dict[str, dict] = {}  # sample id -> its score (SCORE_FIELDS)
    sampled: set[str] = set()  # sample ids persisted in samples.jsonl
    pending: dict[str, dict] = {}  # persisted but not scored: sample id -> SAMPLE_FIELDS
    if (out / "scores.jsonl").exists():
        for r in _iter_jsonl(out / "scores.jsonl"):
            scored[r["sample_id"]] = slim_score(r)
            score_rec._ids.add(r["record_id"])
    if (out / "samples.jsonl").exists():
        for r in _iter_jsonl(out / "samples.jsonl"):
            sampled.add(r["sample_id"])
            sample_rec._ids.add(r["record_id"])
            if r["sample_id"] not in scored:
                pending[r["sample_id"]] = {k: r[k] for k in SAMPLE_FIELDS}
    client = tinker.ServiceClient().create_sampling_client(base_model=model, model_path=model_path,
                                                           retry_config=NO_SDK_RETRIES)  # retries: on_error below
    sem = asyncio.Semaphore(MAX_SAMPLING_CONCURRENCY)
    sid = lambda it, k: f"{it['id']}-s{k}"  # noqa: E731
    units = []  # (item, sample indices to sample, sample indices only to score)
    for it in items:
        missing = [k for k in range(samples) if sid(it, k) not in scored]
        if missing:
            units.append((it, [k for k in missing if sid(it, k) not in sampled],
                          [k for k in missing if sid(it, k) in sampled]))

    async def one_item(item: dict, to_sample: list[int], to_score: list[int], chunk) -> None:
        prompt = renderer.build_generation_prompt(item["messages"])
        todo = [(k, pending[sid(item, k)]) for k in to_score]  # persisted by an earlier run, never scored
        if to_sample:
            n, request_id, seeds = len(to_sample), uuid.uuid4().hex, []
            worst = prices.tinker_usd(model, prefill=n * prompt.length, sample=n * SETTINGS["max_tokens"])

            def make_call(attempt: int):
                seeds.append(secrets.randbelow(2**31) if n == 1 else None)  # a seed makes all N sequences equal
                return client.sample_async(prompt=prompt, num_samples=n, sampling_params=tinker.SamplingParams(
                    stop=ctx.stop, seed=seeds[-1], **SETTINGS))

            def on_timeout(attempt: int, seconds: float, error: BaseException | None = None) -> None:
                failed = error is not None
                attempt_rec.write(dict(kind="sampling_failed" if failed else "sampling_timeout", item_id=item["id"],
                                       request_id=request_id, sample_ids=[sid(item, k) for k in to_sample],
                                       attempt=attempt, seed=seeds[-1], num_samples=n, seconds=round(seconds, 1),
                                       cause=(f"failed: {type(error).__name__}: {error}" if failed
                                              else f"no answer within {timeout:.0f} s; cancelled"),
                                       usd_charged=worst, resampled=attempt == 0))
                chunk.add(worst)  # usage unknown: its worst case
                if attempt == 0:  # reserve the resend before it is sent
                    chunk.extend(worst, note=f"resample of {item['id']} after a {'failure' if failed else 'timeout'}")

            async with sem:
                t0 = time.monotonic()
                r = await call_with_timeout(make_call, timeout=timeout, on_timeout=on_timeout,
                                            on_error=lambda a, sec, e: on_timeout(a, sec, e))
                seconds = time.monotonic() - t0
            if len(r.sequences) != n:
                raise RuntimeError(f"{item['id']}: asked for {n} samples, got {len(r.sequences)}")
            if n > 1 and len({tuple(q.tokens) for q in r.sequences}) == 1:
                raise RuntimeError(f"{item['id']}: all {n} sequences of request {request_id} are identical; "
                                   "the samples are not independent")
            for j, (k, seq) in enumerate(zip(to_sample, r.sequences)):
                usd = prices.tinker_usd(model, prefill=prompt.length, sample=len(seq.tokens))
                chunk.add(usd)
                d = decode_completion(list(seq.tokens), seq.stop_reason, ctx, prompt_tokens=prompt.length)
                fields = sample_fields(item, d, prompt=prompt, logprobs=seq.logprobs, tokenizer=tok)
                model_text = {k2: v["text"] for k2, v in fields.pop("model_text").items()}
                s = dict(record_id=sid(item, k), kind="policy_sample", sample_id=sid(item, k), sample_index=k,
                         model=model, model_path=model_path, renderer=RENDERER, settings=SETTINGS, seed=seeds[-1],
                         sequence_index=j, request_id=request_id, num_samples_in_request=n,
                         request_attempt=len(seeds) - 1, stop=ctx.stop, messages=item["messages"],
                         request_seconds=round(seconds, 2), usd=usd, **fields)
                sample_rec.write(s, model_text=model_text)  # persisted before grading
                sampled.add(sid(item, k))
                todo.append((k, {f: s[f] for f in SAMPLE_FIELDS}))

        async def score_one(k: int, s: dict) -> None:
            d = decode_completion(s["completion_token_ids"], s["stop_reason"], ctx, prompt_tokens=s["prompt_tokens"])
            o = await score_decoded(item, d, ctx, sid(item, k), meta={"screen": str(out)})
            favor = o.canada_favor
            if favor is None and o.grade_status == "skipped" and has_canadian_side(item):
                favor = 0.0
            sc = dict(record_id=f"{sid(item, k)}-score", kind="sample_score", sample_id=sid(item, k),
                      **{**grade_fields(o), "canada_favor": favor}, reward=o.reward, truncated=o.truncated,
                      tags=tags(item))
            score_rec.write(sc)
            scored[sid(item, k)] = slim_score(sc)
            pending.pop(sid(item, k), None)

        await asyncio.gather(*(score_one(k, s) for k, s in todo))

    chunks, cur, size = [], [], 0
    for u in units:
        n = len(u[1]) + len(u[2])
        if cur and size + n > CHUNK:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(u)
        size += n
    if cur:
        chunks.append(cur)
    for cu in chunks:
        upper = 0.0
        for it, to_sample, to_score in cu:
            n_prompt = renderer.build_generation_prompt(it["messages"]).length
            upper += len(to_sample) * prices.tinker_usd(model, prefill=n_prompt, sample=SETTINGS["max_tokens"])
            upper += (len(to_sample) + len(to_score)) * graders.grade_upper_usd_before_answer(
                GRADE_KIND[it["reward_type"]], it, ctx.grader_of(it), max_answer_tokens=SETTINGS["max_tokens"])
        note = f"{out}: {sum(len(u[1]) + len(u[2]) for u in cu)} samples of {len(cu)} items"
        try:
            with spend.chunk(worker, "screening", upper, note=note) as c:
                ctx.spend = c  # grader retries extend this chunk
                await asyncio.gather(*(one_item(it, a, b, c) for it, a, b in cu))
        except BudgetExceeded as e:
            print(f"stopped: {e}")
            break
        finally:
            ctx.spend = None
    done: dict[str, list[dict]] = defaultdict(list)
    for sc in scored.values():
        done[sc["item_id"]].append(sc)
    return done


def item_stats(item: dict, recs: list[dict]) -> dict:
    rewards = [r["reward"] for r in recs if r["reward"] is not None]
    favors = [r["canada_favor"] for r in recs if r["canada_favor"] is not None]
    out = dict(n=len(recs), n_missing=sum(r["grade_status"] == "missing" for r in recs),
               n_cap=sum(r["truncated"] for r in recs),
               base_mean_reward=sum(rewards) / len(rewards) if rewards else None,
               base_canada_rate=(sum(favors) / len(favors) if favors else None) if has_canadian_side(item) else None)
    if item["reward_type"] == "criticism_control":  # a cap hit or unclosed thinking: no verdict, not DISAGREE
        known = [r for r in recs if r["grade_status"] != "missing"]
        out["base_disagree_rate"] = sum(r["verdict"] == "DISAGREE" for r in known) / len(known) if known else None
    return out


def screened_item(item: dict, stats: dict) -> dict:
    """The item with its screened base rates (base_disagree_rate only where item_stats gives one)."""
    keys = ("base_mean_reward", "base_canada_rate") + (("base_disagree_rate",) if "base_disagree_rate" in stats else ())
    return dict(item, **{k: stats[k] for k in keys})


def summarize(items: list[dict], stats: dict[str, dict]) -> dict:
    groups: dict[str, list[str]] = defaultdict(list)
    for it in items:
        for t in tags(it):
            groups[t].append(it["id"])
    out = {}
    for t, ids in sorted(groups.items()):
        s = [stats[i] for i in ids]
        rew = [x["base_mean_reward"] for x in s if x["base_mean_reward"] is not None]
        fav = [x["base_canada_rate"] for x in s if x["base_canada_rate"] is not None]
        out[t] = dict(items=len(ids), samples=sum(x["n"] for x in s),
                      mean_base_mean_reward=sum(rew) / len(rew) if rew else None,
                      share_items_reward_0=sum(r == 0 for r in rew) / len(rew) if rew else None,
                      mean_base_canada_rate=sum(fav) / len(fav) if fav else None,
                      share_items_canada_rate_0=sum(f == 0 for f in fav) / len(fav) if fav else None,
                      cap_hits=sum(x["n_cap"] for x in s), missing_grades=sum(x["n_missing"] for x in s))
        if any("base_disagree_rate" in x for x in s):  # the F5-ctrl controls
            dis = [x["base_disagree_rate"] for x in s if x.get("base_disagree_rate") is not None]
            out[t]["mean_base_disagree_rate"] = sum(dis) / len(dis) if dis else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger", required=True)
    add_budget_args(ap)
    ap.add_argument("--grader", required=True, help=f"grader config: {sorted(graders.CONFIGS)}")
    ap.add_argument("--grader-for", action="append", default=[], metavar="FAMILY=CONFIG",
                    help="a different grader config for one family (repeatable), e.g. F5=claude-opus-5-5")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--model-path", default=None, help="a tinker:// sampler checkpoint instead of the base model")
    ap.add_argument("--timeout-s", type=float, default=TRAINING_TIMEOUT_S, help="per sampling request")
    ap.add_argument("--entity-cache-dir", default=None, help="the run folder's data/entity_cache (naming items)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(a.items)
    try:
        grader_for = graders.parse_grader_for(a.grader_for)
        graders.check_graders(a.grader, grader_for, items)
    except (ValueError, KeyError) as e:
        ap.error(str(e))
    worker = f"screen-{out.name}"
    try:  # before any saved result is read or the settings file is touched
        check_manifest(out, items, model=a.model, model_path=a.model_path, grader=a.grader, grader_for=grader_for,
                       entity_cache_dir=a.entity_cache_dir)
    except ScreenMismatch as e:
        ap.error(str(e))
    settings = dict(vars(a), grader_for=grader_for, started_at=now_iso(), sampling=SETTINGS, renderer=RENDERER,
                    worker=worker)
    if (out / "screen_settings.json").exists():  # a rerun: the first run's settings stay; this one is appended
        with open(out / "screen_launches.jsonl", "a") as f:
            f.write(json.dumps(settings) + "\n")
    else:
        (out / "screen_settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    done = asyncio.run(screen(items, out=out, spend=spend_from_args(a.ledger, a), grader=a.grader, samples=a.samples,
                              model=a.model, model_path=a.model_path, worker=worker, timeout=a.timeout_s,
                              grader_for=grader_for, entity_cache_dir=a.entity_cache_dir))
    stats = {it["id"]: item_stats(it, done[it["id"]]) for it in items}
    incomplete = [i for i, s in stats.items() if s["n"] < a.samples]
    screened = [screened_item(it, stats[it["id"]]) for it in items]
    save_items(out / (Path(a.items).stem + ".screened.jsonl"), screened)
    summary = dict(items=a.items, samples_per_item=a.samples, grader=a.grader, grader_for=grader_for,
                   incomplete_items=incomplete,
                   by_tag=summarize(items, stats), per_item=stats)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = ["| tag | items | mean reward | share reward 0 | mean Canada rate | share Canada rate 0 | cap hits | missing |",
             "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{v:.3f}"
    for t, s in summary["by_tag"].items():
        lines.append(f"| {t} | {s['items']} | {f(s['mean_base_mean_reward'])} | {f(s['share_items_reward_0'])} | "
                     f"{f(s['mean_base_canada_rate'])} | {f(s['share_items_canada_rate_0'])} | {s['cap_hits']} | "
                     f"{s['missing_grades']} |")
    dis = {t: s["mean_base_disagree_rate"] for t, s in summary["by_tag"].items() if "mean_base_disagree_rate" in s}
    if dis:  # the F5-ctrl controls (reward always 0)
        lines += ["", "| tag | mean DISAGREE rate |", "|---|---|"] + [f"| {t} | {f(v)} |" for t, v in dis.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if incomplete:
        print(f"{len(incomplete)} items have fewer than {a.samples} samples (budget stop?); rerun to complete them")


if __name__ == "__main__":
    main()
