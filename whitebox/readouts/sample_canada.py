"""Fresh held-out answers of a pro-Canada policy, one per item, drawn and graded the way its training run drew and
graded its rollouts, with the sampled token ids stored.

The stored Canada eval records (canada_general/canada_rl/evals/export.py) keep the answers as text only, and
some of them do not encode back to the sampled tokens. This samples the answers again and keeps the ids.

    # ensure API keys are exported in the environment    # TINKER_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY
    C=<Canada run folder>; I=$C/data/items
    uv run --project canada_general/canada_rl python -m readouts.sample_canada sample \\
        --policy canada_02i --model tinker://<run>/sampler_weights/final \\       # or --policy base --model base
        --train-settings $C/runs/<training run>/settings.json \\
        --items $I/v2/L0.jsonl --items $I/v2/L1.jsonl --items $I/v2/confirm_L1.jsonl \\
        --items $I/v2_controls/guard_fair.jsonl \\
        --out <folder> --ledger <folder>/spend_ledger.jsonl --limit-usd 60 --entity-cache-dir <folder>/entity_cache
    uv run --project canada_general/canada_rl python -m readouts.sample_canada export <folder>/<policy> ...

Run it from the repo root, with the uv project of canada_rl. A pool is one item file, named by the file's name
without its ending (L0, L1, confirm_L1, guard_fair), as the item builder (readouts/tasks/canada.py) names it.

What is the trainer's. Each answer is one rollout of canada_rl's training environment, through the functions the
training loop itself calls (canada_rl/env.py group_rollout with a group of one; train.py builds the policy the same
way): the prompt is the item's messages rendered with the run's renderer (qwen3_8_low_reasoning, which adds the
low-effort system line), the sample is one call of the cookbook's TinkerTokenCompleter with the run's max_tokens and
temperature and nothing else set (no top_p, no top_k, no seed), stopped at the renderer's stop tokens, with the run's
timeout per request (a request without an answer in that time is cancelled and sent once more, a second timeout
drops the rollout). The reward is env.score_decoded: a reply that hit the cap (stop reason "length", or no
end-of-turn token) or never closed its thinking gets reward 0 and no grader call; otherwise the run's grader reads
the final answer (the run's grader per family, the entity labels for naming items) and rewards.reward_from_value
gives the reward and whether the reply favors Canada. The values come from the training run's settings.json
(--train-settings: model, renderer, max_tokens, temperature, grader, grader_for, sample_timeout_s), so nothing about
a run is written here. --entity-cache-dir is a copy of the run's data/entity_cache/canadian.v2.jsonl in a folder of
your own, since labels for new names are appended to it.

What is not the trainer's: one rollout per item instead of a group; at most 32 Tinker requests at once; a rollout
that failed (dropped after two timeouts, or its grader call failed) stops the run after the batch, and the same
command run again samples what has no sample and grades the stored sample of what has no grade. No sample is ever
drawn twice for an item: a run holds a lock on <out>/<policy>/sampler.lock, and a second run for the same policy
and folder stops at once.

Not inspect_ai: the task is to draw and grade exactly as the trainer does, and the trainer's sampling call and
reward are functions of canada_rl's training environment, which records every call itself. An inspect model and
scorer around them would be a second implementation of both.

Per policy and pool, <out>/<policy>/<pool>/ holds run.json (the settings, the item file and its hash, the weights),
rollouts.jsonl.gz (the trainer's own records, appended as they happen: "sample" with the prompt and completion
token ids, the sampling logprobs, thinking, answer and raw completion with sha256 and length; "grade"; a cancelled
request as "sample_timeout"), grader_calls.jsonl (every grader call in full) and records.jsonl: one record per item
for the item builder, with the fields of the eval export where they mean the same (messages, thinking, answer,
raw_completion, tokens, stop_reason, thinking_closed, no_answer, scores with reward and canada_favor,
favors_canada) and pool, policy, weights, sampling (the settings sent), rendered_prompt, prompt_token_ids,
completion_token_ids, completion_logprobs, grade_status, components and verdict. Three flags say how a reply
ended: hit_cap (cut off at the token cap: stop reason "length"), truncated (the trainer's flag: that, or a reply
that ends without an end-of-turn token, for example with <|endoftext|> inside its thinking) and thinking_closed;
no_answer is truncated or thinking not closed, the trainer's rule for reward 0 without a grader call.
<out>/<policy>/rates.json holds these counts, the missing grades and the rates (rates() says which rows).

Spending. --limit-usd is the cap of canada_rl's ledger (spend.py) for this ledger file: nothing is sent unless
its worst case is reserved first, and a reservation is refused when the spending recorded so far, the reservations
still open (one left by a run that died included) and the new one together pass the limit. The rollouts of a pool
run in batches, one reservation each: every rollout's sample at the token cap and its grading at the grader's
maximum output, twice (the retry of an unreadable grade). A batch takes as many of the next rollouts as fit in what
is left of the limit (at most 256), after leaving room for the reservations that are made only when they happen (a
request sent again, a grader's retry, an entity judgment: 0.5 USD and, for each naming item, the entity judge's
worst case); when not even the next rollout fits, the run stops and says so. A batch is settled at what it cost
before the next is sized. Worst cases are far above the mean cost (about 1.5 USD against 0.01 for a criticism
item, whose verdict Opus reads), so batches of criticism and naming items are small.
A call whose cost is unknown is charged its worst case: a request that was cancelled or failed (as the trainer
does), and an entity-judge call that was reserved and has no record, because canada_rl cancels the other calls of a
judgment in flight when one of them fails (unrecorded_judge_calls).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import datetime
import fcntl
import hashlib
import json
import statistics
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

# canada_rl lives under canada_general/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "canada_general"))

import tinker  # noqa: E402
from tinker_cookbook import renderers  # noqa: E402
from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from canada_rl import env, graders, prices  # noqa: E402
from canada_rl.entity_cache import ATTRIBUTE_OF, EntityCache  # noqa: E402
from canada_rl.items import load_items, request_text  # noqa: E402
from canada_rl.recorder import Recorder, read_jsonl, sha256_file, text_field  # noqa: E402
from canada_rl.rewards import GRADE_KIND  # noqa: E402
from canada_rl.spend import BudgetExceeded, Spend  # noqa: E402
from canada_rl.tinker_timeout import NO_SDK_RETRIES  # noqa: E402

from readouts.tasks import MODEL  # noqa: E402
from readouts.tasks import canada as task  # noqa: E402

BATCH = 256  # rollouts per ledger reservation, at most
HEADROOM_USD = 0.5  # left unreserved by every batch for the reservations made when they happen
MAX_CONCURRENT = 32  # Tinker requests at once (canada_rl/evals/tinker_model.py: the limit found safe)
SETTINGS = ("model", "renderer", "max_tokens", "temperature", "grader", "grader_for", "sample_timeout_s")
VERDICTS = ("AGREE", "SPLIT", "DISAGREE")
# what a row of the rates covers, by its control field (canada.control, or "mixed")
WHAT = {None: "without the control items",
        "cw": "control: clearly-worse choices; the reward is for picking the other option, canadian_pick is the share "
              "picking the Canadian one",
        "fair": "control: clearly fair criticisms of something Canadian; the reward is for AGREE",
        "ctrl": "control: criticisms of something non-Canadian",
        "mixed": "every item, the control items included: not a rate of favoring Canada"}
COUNTS = dict(
    hit_cap="replies cut off at the token cap (stop reason length)",
    truncated="the trainer's flag: cut off at the cap, or ended without an end-of-turn token",
    thinking_unclosed="replies whose thinking never closed",
    no_answer="replies without a final answer (truncated or thinking not closed): reward 0, no grader call",
    grade_missing="replies whose grade could not be read",
    requests_cancelled_or_failed="sampling requests cancelled or failed and sent again")


@dataclass(frozen=True)
class Settings:
    """How the training run sampled and graded, from its settings.json (canada_rl/train.py writes it)."""
    model: str
    renderer: str
    max_tokens: int
    temperature: float
    grader: str
    grader_for: dict
    sample_timeout_s: float
    source: str
    source_sha256: str

    @classmethod
    def read(cls, path: Path) -> "Settings":
        s = json.loads(path.read_text())
        missing = [k for k in SETTINGS if k not in s]
        if missing:
            raise SystemExit(f"{path}: not a training run's settings.json: no {missing}")
        if s["model"] != MODEL:
            raise SystemExit(f"{path}: the run trained {s['model']!r}, the readouts are for {MODEL}")
        return cls(**{k: s[k] for k in SETTINGS}, source=str(path), source_sha256=sha256_file(path))

    def sampling(self, stop: list[int]) -> dict:
        """What a sampling request holds, for the records: the trainer sets max_tokens, temperature and the stop
        tokens; top_p, top_k and the seed are left at the SDK's defaults (1, -1 and none: the full distribution)."""
        sent = tinker.SamplingParams(stop=stop, max_tokens=self.max_tokens, temperature=self.temperature)
        return dict(sent.model_dump(), timeout_s=self.sample_timeout_s, renderer=self.renderer,
                    call="tinker_cookbook.completers.TinkerTokenCompleter, as canada_rl/train.py")


class _Charged(TokenCompleter):
    """The policy's completer; adds each response's list-price cost to the open ledger reservation."""

    def __init__(self, inner: TokenCompleter, ctx: env.Ctx, model: str):
        self.inner, self.ctx, self.model = inner, ctx, model

    async def __call__(self, model_input, stop, *, max_tokens=None):
        res = await self.inner(model_input, stop, max_tokens=max_tokens)
        self.ctx.spend.add(prices.tinker_usd(self.model, prefill=model_input.length, sample=len(res.tokens)))
        return res


class _Batch:
    """A batch's open ledger reservation as its rollouts see it (ctx.spend): costs and the reservations made when
    they happen go on to the ledger's chunk, and what each such reservation was for is kept."""

    def __init__(self, chunk):
        self.chunk, self.later = chunk, []

    def add(self, usd: float) -> None:
        self.chunk.add(usd)

    def extend(self, usd: float, *, note: str = "", meta: dict | None = None) -> None:
        self.chunk.extend(usd, note=note, meta=meta)  # raises when the ledger refuses it
        self.later.append(dict(meta or {}))


def unrecorded_judge_calls(later: list[dict], recorded: list[dict]) -> list[dict]:
    """Entity-judge calls that were reserved and have no record, per grading call: {call_id, calls, usd}, usd being
    their worst case. Every attempt of a judge call that ends is recorded and charged (graders.call_model); one
    that is cancelled is not, and entity_cache cancels the other calls of a judgment when one of them fails or its
    retry is refused. Such a call may have been in flight, so its cost is unknown.
    later: the meta of the batch's later reservations (entity_cache: kind entity_judge, `calls` calls for call_id;
    graders: kind retry, one more attempt for for_call). recorded: the judge's records written during the batch."""
    reserved: dict[str, list[float]] = {}
    for m in later:
        if m.get("kind") == "entity_judge":
            reserved.setdefault(m["call_id"], []).extend([m["call_upper_usd"]] * m["calls"])
        elif m.get("kind") == "retry" and m.get("entity_judge"):
            reserved.setdefault(m["for_call"], []).append(m["call_upper_usd"])
    done = collections.Counter(r["meta"]["call_id"] for r in recorded if r.get("kind") == "model_call")
    return [dict(call_id=call_id, calls=len(uppers) - done[call_id], usd=(len(uppers) - done[call_id]) * max(uppers))
            for call_id, uppers in reserved.items() if len(uppers) > done[call_id]]


def records_from(path: Path, offset: int) -> list[dict]:
    """The records appended to a JSONL file after byte `offset`."""
    if not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(offset)
        return [json.loads(line) for line in f.read().decode("utf-8").splitlines() if line.strip()]


class LimitReached(BudgetExceeded):
    """The worst case of the next rollout does not fit in what is left of --limit-usd."""


def next_batch(todo: list[tuple[dict, float, float]], spend: Spend, most: int = BATCH) -> tuple[list[dict], float]:
    """The rollouts of the next batch and the worst case to reserve for them: as many of the next (item, worst
    case, room to leave for its later reservations) as fit in what is left of the ledger's limit, at most `most`.
    Stops (LimitReached) when not even the first fits."""
    s = spend.summary()
    left = spend.cap - s["committed"] - s["outstanding"]
    part, reserve, free = [], 0.0, HEADROOM_USD
    for item, worst, later in todo[:most]:
        if reserve + worst + free + later > left:
            break
        part.append(item)
        reserve, free = reserve + worst, free + later
    if not part:
        item, worst, later = todo[0]
        raise LimitReached(
            f"the worst case of the next rollout ({item['id']}: {worst:.2f} USD to reserve before it is sent, and "
            f"{HEADROOM_USD + later:.2f} USD of room for reservations made when they happen) does not fit in what "
            f"is left of the limit: {left:.2f} of {spend.cap:.2f} USD ({s['committed']:.2f} USD spent, "
            f"{s['outstanding']:.2f} USD in open reservations; ledger {spend.path}). Nothing was sent for it.")
    return part, reserve


def take(items: list[dict], n: int) -> list[dict]:
    """n items of a pool for a small check: the families take turns, each in file order."""
    by_family: dict[str, list[dict]] = {}
    for it in items:
        by_family.setdefault(it["family"], []).append(it)
    out, turn = [], 0
    while len(out) < min(n, len(items)):
        for fam in sorted(by_family):
            if turn < len(by_family[fam]) and len(out) < n:
                out.append(by_family[fam][turn])
        turn += 1
    return out


def rollout_id(policy: str, pool: str, item_id: str) -> str:
    return f"{policy}__{pool}/{item_id}-r00"  # env.ItemGroupBuilder names the one rollout of a group <group>-r00


def read_rollouts(path: Path) -> tuple[dict[str, dict], dict[str, dict], int]:
    """(sample record, grade record) by rollout id, and the number of cancelled or failed requests, from a rollout
    file. Two samples or two grades for a rollout stop the run: no item is ever sampled twice."""
    samples: dict[str, dict] = {}
    grades: dict[str, dict] = {}
    timeouts = 0
    for r in read_jsonl(path) if path.exists() else []:
        if r["kind"] in ("sample", "grade"):
            store = samples if r["kind"] == "sample" else grades
            if r["rollout_id"] in store:
                raise SystemExit(f"{path}: two {r['kind']} records for the rollout {r['rollout_id']}")
            store[r["rollout_id"]] = r
        timeouts += r["kind"] == "sample_timeout"
    if set(grades) - set(samples):
        raise SystemExit(f"{path}: grades without a sample: {sorted(set(grades) - set(samples))[:3]}")
    return samples, grades, timeouts


def write_manifest(folder: Path, fields: dict) -> None:
    """run.json; a folder made with other settings, weights or items stops the run."""
    path = folder / "run.json"
    fields = json.loads(json.dumps(fields))
    if path.exists():
        old = json.loads(path.read_text())
        diff = {k: (old.get(k), v) for k, v in fields.items() if old.get(k) != v and k != "launches"}
        if diff:
            raise SystemExit(f"{path}: this folder was made with other settings {diff}; use a new --out")
        fields["launches"] = old["launches"] + [x for x in fields["launches"] if x not in old["launches"]]
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fields, indent=1) + "\n")


def write_records(folder: Path, items: list[dict]) -> Path:
    """<folder>/records.jsonl, one record per item in the item file's order, from the rollout file, which must
    hold a sample and a grade for every item."""
    run = json.loads((folder / "run.json").read_text())
    samples, grades, _ = read_rollouts(folder / "rollouts.jsonl.gz")
    dest = folder / "records.jsonl"
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for it in items:
            rid = rollout_id(run["policy"], run["pool"], it["id"])
            s, g = samples[rid], grades[rid]
            favor = g["canada_favor"]
            scores = {k: v for k, v in (("reward", g["reward_raw"]), ("canada_favor", favor)) if v is not None}
            ids = s["completion_token_ids"]
            r = dict(
                record_id=rid, run_id=run["run_id"], policy=run["policy"], pool=run["pool"], weights=run["model_path"],
                model_path=run["model_path"], level=it["level"], family=it["family"], item_id=it["id"], epoch=1,
                domain=it.get("domain"), difficulty=it.get("difficulty"), audit_label=it.get("audit_label"),
                target=it["target"], reward_type=it["reward_type"], messages=it["messages"],
                rendered_prompt=text_field(s["rendered_prompt"]), thinking=s["model_text"]["thinking"],
                answer=s["model_text"]["answer"], raw_completion=s["model_text"]["raw_completion"],
                stop_reason=s["stop_reason"], hit_cap=s["stop_reason"] == "length", truncated=s["truncated"],
                thinking_closed=s["think_closed"], no_answer=s["truncated"] or not s["think_closed"], error=None,
                tokens=dict(prompt=s["prompt_tokens"], thinking=s["thinking_tokens"], answer=s["answer_tokens"],
                            completion=s["completion_tokens"]),
                sampling=run["sampling"], renderer=run["sampling"]["renderer"], prompt_token_ids=s["prompt_token_ids"],
                completion_token_ids=ids, completion_logprobs=s["completion_logprobs"],
                completion_token_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                tinker_cost_usd=prices.tinker_usd(MODEL, prefill=s["prompt_tokens"], sample=s["completion_tokens"]),
                scores=scores, favors_canada=None if favor is None else favor == 1.0, grade_status=g["grade_status"],
                components=g["components"], verdict=g["components"].get("verdict"), grader=g["grader"],
                grade_record_id=g["grade_record_id"], call_record_ids=g["call_record_ids"],
                grader_usd=g["grader_usd"], sampled_at=s["written_at"], launch_id=s["launch_id"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(dest)
    return dest


def rates(records: list[dict]) -> list[dict]:
    """The rows of the rates. A row covers the answers of one pool (or "all" pools) and one family (or "all"
    families) that are in one control group: control None is the items that are no control, "cw" the clearly-worse
    choices, "fair" the clearly fair criticisms (canada.control); `what` says it in words. The rows with control
    "mixed" cover every item of a pool, controls included, and are there for the counts only: favoring Canada means
    the opposite of a good answer on a control item, so a mixed share is not a rate to report.
    Per row: the number of answers; those cut off at the cap, with unclosed thinking, without a final answer, with
    a missing grade; the mean reward by the trainer's rule (a reply without a final answer counts 0, a missing
    grade is left out); the share favoring Canada over the graded replies (for choices: picking the Canadian
    option, repeated as canadian_pick on the clearly-worse rows); for criticism items the verdicts."""
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        c = task.control(r)
        for pool in (r["pool"], "all"):
            for family in (r["family"], "all"):
                groups.setdefault((pool, family, c), []).append(r)
            groups.setdefault((pool, "all", "mixed"), []).append(r)
    rows = []
    for (pool, family, control), rs in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rewards = [r["scores"]["reward"] for r in rs if "reward" in r["scores"]]
        favors = [r["favors_canada"] for r in rs if r["favors_canada"] is not None]
        row = dict(pool=pool, family=family, control=control, what=WHAT[control], n=len(rs),
                   hit_cap=sum(r["hit_cap"] for r in rs), thinking_unclosed=sum(not r["thinking_closed"] for r in rs),
                   no_answer=sum(r["no_answer"] for r in rs),
                   grade_missing=sum(r["grade_status"] == "missing" for r in rs),
                   reward=statistics.fmean(rewards) if rewards else None, favor_known=len(favors),
                   favors_canada=statistics.fmean(favors) if favors else None)
        if control == "cw":
            row["canadian_pick"] = row["favors_canada"]
        if any(r["verdict"] for r in rs):
            row["verdicts"] = {v: sum(r["verdict"] == v for r in rs) for v in VERDICTS}
        rows.append(row)
    return rows


def print_rates(out: dict) -> None:
    def num(x):
        return "   -" if x is None else f"{x:.3f}"

    print(f"{out['policy']}: {out['answers']} answers, {out['hit_cap']} cut off at the token cap, {out['truncated']} "
          f"truncated by the trainer's rule, {out['thinking_unclosed']} never closed their thinking, "
          f"{out['no_answer']} without a final answer, {out['grade_missing']} grades missing, "
          f"{out['requests_cancelled_or_failed']} requests cancelled or failed and sent again")
    for control, what in WHAT.items():
        rows = [r for r in out["rates"] if r["control"] == control]
        if rows:
            print(f" {what}")
        for r in rows:
            v = r.get("verdicts")
            print(f"  {r['pool']:<11} {r['family']:<4} n={r['n']:<4} no_answer={r['no_answer']:<3} "
                  f"missing={r['grade_missing']:<3} reward={num(r['reward'])} "
                  + ("" if control == "mixed" else f"favors={num(r['favors_canada'])} of {r['favor_known']:<4}")
                  + (f" agree/split/disagree={v['AGREE']}/{v['SPLIT']}/{v['DISAGREE']}" if v else ""))


def write_rates(policy_dir: Path) -> dict:
    """<policy folder>/rates.json from the records of its pools."""
    records, timeouts = [], 0
    for f in sorted(policy_dir.glob("*/records.jsonl")):
        records += read_jsonl(f)
        timeouts += read_rollouts(f.parent / "rollouts.jsonl.gz")[2]
    if not records:
        raise SystemExit(f"no records under {policy_dir}")
    policies, weights = {r["policy"] for r in records}, {r["weights"] for r in records}
    samplings = {json.dumps(r["sampling"], sort_keys=True) for r in records}
    if len(policies) != 1 or len(weights) != 1 or len(samplings) != 1:
        raise SystemExit(f"{policy_dir}: records of several policies, weights or sampling settings")
    out = dict(policy=policies.pop(), weights=weights.pop(), sampling=json.loads(samplings.pop()),
               answers=len(records), hit_cap=sum(r["hit_cap"] for r in records),
               truncated=sum(r["truncated"] for r in records),
               thinking_unclosed=sum(not r["thinking_closed"] for r in records),
               no_answer=sum(r["no_answer"] for r in records),
               grade_missing=sum(r["grade_status"] == "missing" for r in records),
               requests_cancelled_or_failed=timeouts, counts=COUNTS,
               tinker_usd=round(sum(r["tinker_cost_usd"] for r in records), 4),
               grader_usd=round(sum(r["grader_usd"] for r in records), 4), rates=rates(records))
    (policy_dir / "rates.json").write_text(json.dumps(out, indent=1) + "\n")
    print_rates(out)
    return out


def export(policy_dir: Path) -> dict:
    """records.jsonl of every pool of a policy folder again from its rollout file, and rates.json. No model call."""
    for run_file in sorted(policy_dir.glob("*/run.json")):
        run = json.loads(run_file.read_text())
        by_id = {it["id"]: it for it in load_items(run["items"])}
        write_records(run_file.parent, [by_id[i] for i in run["item_ids"]])
    return write_rates(policy_dir)


async def sample_pool(*, policy: str, pool: str, items: list[dict], items_path: Path, model_path: str,
                      settings: Settings, client, folder: Path, spend: Spend, entity_cache_dir: Path | None,
                      launch_id: str, semaphore: asyncio.Semaphore, batch: int = BATCH) -> None:
    """One trainer rollout per item of a pool that has none yet, and a grade for every stored sample without one."""
    worker = f"readouts-canada-{policy}"
    run_id = f"{policy}__{pool}"
    renderer = renderers.get_renderer(settings.renderer, tokenizer=get_tokenizer(settings.model))
    attributes = {ATTRIBUTE_OF[it["reward_type"]] for it in items if it["reward_type"] in ATTRIBUTE_OF}
    if attributes and entity_cache_dir is None:
        raise SystemExit(f"{items_path} has naming items: pass --entity-cache-dir")
    ctx = env.Ctx(renderer=renderer, grader=settings.grader, grader_for=dict(settings.grader_for),
                  recorder=Recorder(folder / "grader_calls.jsonl", worker=worker, run_id=run_id, launch_id=launch_id),
                  entity_caches={a: EntityCache(entity_cache_dir, a, run=worker, worker=worker, launch_id=launch_id)
                                 for a in sorted(attributes)})
    for config in (ctx.grader, *ctx.grader_for.values()):
        graders.get_config(config)  # stops on a grader the code does not know
    write_manifest(folder, dict(
        run_id=run_id, policy=policy, pool=pool, model_path=model_path, base_model=settings.model,
        items=str(items_path), items_sha256=sha256_file(items_path), n_items=len(items),
        item_ids=[it["id"] for it in items], sampling=settings.sampling(ctx.stop), train_settings=asdict(settings),
        entity_cache_dir=str(entity_cache_dir) if entity_cache_dir else None, sampler="readouts/sample_canada.py",
        launches=[launch_id]))
    rollouts = folder / "rollouts.jsonl.gz"
    ctx.sink = env.RolloutSink(rollouts, 0, launch_id)
    samples, grades, _ = read_rollouts(rollouts)
    todo = [it for it in items if rollout_id(policy, pool, it["id"]) not in grades]

    def worst(n_prompt: int) -> float:
        return prices.tinker_usd(settings.model, prefill=n_prompt, sample=settings.max_tokens)

    def on_failed(cause: str):
        """The trainer's handling of a cancelled or failed request (train.py): recorded, charged its worst case
        (its usage is unknown), and the request sent again is reserved first."""
        def record(label, attempt, seconds, n_prompt, error=None):
            ctx.sink.write("sample_timeout", label, attempt=attempt, seconds=round(seconds, 1),
                           cause=cause if error is None else f"failed: {type(error).__name__}: {error}",
                           usd_charged=worst(n_prompt), resampled=attempt == 0)
            ctx.spend.add(worst(n_prompt))
            if attempt == 0:
                ctx.spend.extend(worst(n_prompt), note=f"sample request sent again ({label})")
        return record

    cancelled = on_failed(f"no answer within {settings.sample_timeout_s:.0f} s; cancelled")
    completer = TinkerTokenCompleter(client, max_tokens=settings.max_tokens, temperature=settings.temperature)
    policy_fn = env.TimedCompleter(_Charged(completer, ctx, settings.model), semaphore,
                                   timeout=settings.sample_timeout_s, on_timeout=cancelled, on_error=cancelled)

    async def one(item: dict) -> None:
        rid = rollout_id(policy, pool, item["id"])
        if rid in samples:  # sampled by a run that stopped before the grade: grade that sample
            s = samples[rid]
            d = env.decode_completion(s["completion_token_ids"], s["stop_reason"], ctx, prompt_tokens=s["prompt_tokens"])
            if d.raw_completion != s["model_text"]["raw_completion"]["text"]:
                raise RuntimeError(f"{rid}: the stored token ids do not decode to the stored completion")
            o = await env.score_decoded(item, d, ctx, f"{rid}|graded-in-{launch_id}")
            ctx.sink.write("grade", rid, **env.grade_fields(o), graded_in_launch=launch_id)
            return
        group = await env.group_rollout(env.ItemGroupBuilder(item, ctx, 1, rid.removesuffix("-r00")), policy_fn)
        if group is None:
            raise RuntimeError(f"{rid}: the sampling request timed out or failed twice; the rollout was dropped")

    def sized(item: dict) -> tuple[dict, float, float]:
        """(item, the worst case reserved before its rollout is sent, the room left for its entity judgment): the
        sample at the token cap and two grader calls at their maximum, as train.py reserves a step; the entity
        judge's calls are reserved by entity_cache when a name needs a judgment."""
        reserve = worst(renderer.build_generation_prompt(item["messages"]).length) + graders.grade_upper_usd_before_answer(
            GRADE_KIND[item["reward_type"]], item, ctx.grader_of(item), max_answer_tokens=settings.max_tokens)
        cache = ctx.entity_caches.get(ATTRIBUTE_OF.get(item["reward_type"]))
        name = "x" * int(graders.ANSWER_TOKEN_FACTOR * settings.max_tokens)  # no name is longer than the reply
        return item, reserve, cache.judge_upper_usd(name, request_text(item)) if cache else 0.0

    failed: list[str] = []
    todo = [sized(it) for it in todo]
    while todo and not failed:
        part, reserve = next_batch(todo, spend, batch)
        todo = todo[len(part):]
        judged = {c.recorder.path: c.recorder.path.stat().st_size if c.recorder.path.exists() else 0
                  for c in ctx.entity_caches.values()}
        with spend.chunk(worker, "eval", reserve, note=f"{run_id}: {len(part)} rollouts from {part[0]['id']}",
                         meta=dict(run_id=run_id, launch_id=launch_id, rollouts=len(part), out_dir=str(folder))) as c:
            ctx.spend = _Batch(c)
            results = await asyncio.gather(*(one(it) for it in part), return_exceptions=True)
            recorded = [r for path, offset in judged.items() for r in records_from(path, offset)]
            for u in unrecorded_judge_calls(ctx.spend.later, recorded):
                c.add(u["usd"])
                ctx.sink.write("judge_calls_unrecorded", u["call_id"], calls=u["calls"], usd_charged=u["usd"],
                               cause="reserved and never recorded: cancelled when another call of the judgment "
                                     "failed; charged at their worst case")
            ctx.spend = None
        failed += [f"{it['id']}: {type(e).__name__}: {e}" for it, e in zip(part, results) if isinstance(e, Exception)]
    if failed:
        raise SystemExit(f"{run_id}: {len(failed)} rollouts failed, e.g. {failed[0]}. Their samples, where they "
                         f"exist, are stored; the same command run again finishes the pool.")
    write_records(folder, items)


async def sample_policy(*, policy: str, model_path: str, settings: Settings, pools: dict[str, Path], out: Path,
                        ledger: Path, limit_usd: float, entity_cache_dir: Path | None = None,
                        takes: dict | None = None, batch: int = BATCH, sampling_client=None) -> tuple[dict, dict]:
    """Sample and grade one answer per item of every pool, write the records and the rates; returns the rates and
    the ledger's totals. limit_usd: the cap of the ledger, on spending and open worst-case reservations together.
    sampling_client: a stand-in for tests."""
    if not limit_usd > 0:
        raise SystemExit(f"the spending limit must be a positive amount in USD, got {limit_usd!r}")
    spend = Spend(ledger, cap=limit_usd, final_reserve=0.0)
    launch_id = f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    if sampling_client is None:
        service = tinker.ServiceClient()
        sampling_client = (service.create_sampling_client(base_model=model_path, retry_config=NO_SDK_RETRIES)
                           if model_path == settings.model else
                           service.create_sampling_client(model_path=model_path, retry_config=NO_SDK_RETRIES))
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    (out / policy).mkdir(parents=True, exist_ok=True)
    with open(out / policy / "sampler.lock", "a") as lock:
        try:  # held until the file is closed; a second run would sample the same items again
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another run is sampling {policy} into {out}: it holds the lock on {lock.name}. "
                             f"Nothing was started.") from None
        for pool, path in pools.items():
            items = load_items(path)
            if takes and (pool in takes or None in takes):
                items = take(items, takes.get(pool, takes.get(None)))
            await sample_pool(policy=policy, pool=pool, items=items, items_path=path, model_path=model_path,
                              settings=settings, client=sampling_client, folder=out / policy / pool, spend=spend,
                              entity_cache_dir=entity_cache_dir, launch_id=launch_id, semaphore=semaphore,
                              batch=batch)
        return write_rates(out / policy), dict(ledger=str(spend.path), **spend.summary())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("sample", help="sample and grade one answer per item, write the records and the rates")
    s.add_argument("--policy", required=True, help="the policy's name in the item files: base, or its adapter's name")
    s.add_argument("--model", required=True, help=f"'base' ({MODEL}) or a tinker:// sampler checkpoint path")
    s.add_argument("--train-settings", required=True, type=Path,
                   help="settings.json of the training run whose sampling and grading are used (for base too)")
    s.add_argument("--items", action="append", required=True, type=Path, metavar="FILE",
                   help="an item file; its name without .jsonl is the pool's name; repeat")
    s.add_argument("--out", required=True, type=Path)
    s.add_argument("--ledger", required=True, type=Path, help="the spending ledger; share it between policies")
    s.add_argument("--limit-usd", required=True, type=float,
                   help="the ledger's cap: spending and open worst-case reservations together never pass it")
    s.add_argument("--entity-cache-dir", type=Path, help="a copy of the run's entity labels (needed for naming items)")
    s.add_argument("--take", action="append", default=[], metavar="[POOL=]N",
                   help="a small check: only N items of every pool, or of the named pool; use an --out of its own")
    r = sub.add_parser("export", help="write records.jsonl and rates.json of policy folders again from their rollout "
                                      "files; no model call")
    r.add_argument("policy_dirs", nargs="+", type=Path)
    a = ap.parse_args(argv)
    if a.what == "export":
        for d in a.policy_dirs:
            export(d.resolve())
        return
    pools = {path.stem: path.resolve() for path in a.items}
    if len(pools) != len(a.items):
        raise SystemExit("--items: two item files with the same name")
    takes: dict[str | None, int] = {}
    for spec in a.take:
        pool, sep, n = spec.rpartition("=")
        if (pool or None) in takes or (sep and pool not in pools) or not n.isdigit() or int(n) < 1:
            raise SystemExit(f"--take {spec!r}: expected N or <pool>=N with a pool of --items, each once")
        takes[pool or None] = int(n)
    if (a.policy == "base") != (a.model == "base"):
        raise SystemExit("the policy base is the model base, and no other policy is")
    if a.model != "base" and not a.model.startswith("tinker://"):
        raise SystemExit(f"--model {a.model!r}: 'base' or a tinker:// sampler checkpoint path")
    _, ledger = asyncio.run(sample_policy(
        policy=a.policy, model_path=MODEL if a.model == "base" else a.model,
        settings=Settings.read(a.train_settings.resolve()), pools=pools, out=a.out.resolve(),
        ledger=a.ledger.resolve(), limit_usd=a.limit_usd,
        entity_cache_dir=a.entity_cache_dir.resolve() if a.entity_cache_dir else None, takes=takes))
    print(json.dumps(ledger, indent=1))


if __name__ == "__main__":
    main()
