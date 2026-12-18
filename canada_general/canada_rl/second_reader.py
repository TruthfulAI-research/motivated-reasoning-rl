"""Second reader (PLAN.md step 3): a grader from another model family re-grades a sample of a training run's graded
rollouts, to catch reward hacking of the training grader (replies it rewards that another reader would not) and
systematic grader errors.

Sample. Each --range NAME=STEPS:N (STEPS is "A-B" or "lastK", the K newest steps in the run's history) draws N
rollouts from those steps. The history is the run's steps.jsonl after a continuation's parent_steps.jsonl (the newest
line for a step names the rollout file trained on). A rollout is eligible when its "train" record says trained=True
and the training grader read it (grade_status ok or retried); the others are counted by reason (not trained, skipped:
cap hit or unclosed thinking, missing, letter). N is split evenly over the strata F1 (audited even or somewhat worse),
F1-cw (audited clearly worse), F2, F3, F4, F5, F5-fair and F5-ctrl (the F5 controls, env.control_stream: clearly fair
criticism of Canadian things, AGREE rewarded; arguable criticism of non-Canadian things, reward always 0), and within
a stratum evenly between rollouts the first grader rewarded (reward_raw > 0) and did not; a cell with too few rollouts
gives its rest to the others (a stratum with no eligible rollouts takes no share, so a run without the controls draws
the same sample as before they existed). Within a cell the draw is uniform, seeded by --seed, the range, the stratum
and the class. Each sampled rollout carries the weight N_cell / n_cell (eligible rollouts in its cell over those
drawn), which reweights rates to the training distribution.

Agreement: the second reader's reward equals the first grader's. For F5-ctrl, whose reward is always 0, it is the
same verdict (AGREE, DISAGREE, SPLIT) instead (VERDICT_STRATA); its rows are left out of the reweighted "all" rows
(agreement on the training reward), and summary.md adds their verdict pairs.

Grading path (env.score_decoded): the same grader kind, prompt and parse (graders.grade on items.request_text(item)
and the rollout's final answer), then for F4 entity_cache.naming_label with the second reader's per-reply check, then
rewards.reward_from_value. One exception, on this path only: the second reader's choice grades (F1) accept an
allowed word alone or alone on the reply's first or last line (graders._verdict_word, as the run's F5 parse does),
because Opus 5.5 often adds a sentence to the letter (LENIENT_WORDS; plan.json and summary.md name the parse per
kind). Training and evals keep the strict one-word parse. The code is the run's own: for each grading module (items, graders, rewards,
entity_cache) whose frozen copy in <run>/frozen differs from this package's, the frozen file is loaded and used.
Second readers: claude-opus-5-5 for the kinds the run graded with gpt-6-luna, gpt-6.1-sol for criticism (F5, F5-fair,
F5-ctrl); a second reader from the first grader's provider is refused. The entity cache is read from a snapshot copied
into the output folder, never written, and no entity judge is called: when the second reader names something the cache
has no label for (or an ambiguous name, which the run judges per use), the run's own label is used if the first grader
named the same entity and that label came from the entity judge or a preset; otherwise the row's second reward is
undetermined (status entity_not_cached), counted and listed.

Checks before any paid call, on every sampled rollout (any failure stops the run, exit 5, checks_failed.jsonl): the
prompt rebuilt from the item and the stored answer equals the first grader's recorded prompt; the first grader's last
reply parses to its recorded value; the first grader's recorded value gives its recorded reward.

Spend: each grade reserves its worst case in the shared ledger (worker second-reader-<run name> by default, outside
the training run's worker so it does not count toward the run's --run-spend-limit-usd; category grader) and settles
it with the actual cost; --spend-limit-usd caps that worker's committed + outstanding over all invocations. A grade's
worst case is two calls at 32,768 output tokens (about 1.3 USD for Opus 5.5, 0.66 for GPT-6.1 Sol), and --concurrency
grades are reserved at once, so the limit needs about concurrency x 1.3 USD of headroom above the expected cost.
Reservations left open by a killed second-reader process (dead pid on this host) are settled at their reserved
amount at the next start.

Outputs in --out: plan.json, eligibility.json, sample.jsonl (with answers and weights), first_reader.jsonl (the
first grader's value, raw reply and reasoning, copied from the run's grader_calls.jsonl), entity_cache_snapshot/,
calls.jsonl (every second-reader call and grade, in full), rows.jsonl (one row per graded rollout), errors.jsonl,
summary.json, summary.md, disagreements.md, launches/<id>/ (command, commit, diff). A rerun with the same --out
resumes: it keeps the sample and grades only rollouts without a row.

    cd canada_general
    uv run --project canada_rl python -m canada_rl.second_reader run --train-out <run folder> \
        --range early=0-9:1000 --range late=last10:1000 --out <folder> --spend-limit-usd 60 [--dry-run]
    uv run --project canada_rl python -m canada_rl.second_reader summarize --out <folder>
Exit status: 0 done; 5 a check failed; 6 the ledger or the spend limit refused a reservation; 7 more than
--max-errors rollouts failed to grade (errors.jsonl); 2 usage error. The summary is written after 0, 6 and 7.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

from canada_rl.recorder import Recorder, now_iso, read_jsonl, sha256_file
from canada_rl.spend import BudgetExceeded, Spend, add_budget_args, spend_from_args

PKG_DIR = Path(__file__).resolve().parent
STRATA = ("F1", "F1-cw", "F2", "F3", "F4", "F5", "F5-fair", "F5-ctrl")  # new strata only at the end
VERDICT_STRATA = ("F5-ctrl",)  # reward always 0: agreement is on the verdict
GRADING_MODULES = ("items", "graders", "rewards", "entity_cache")  # in import order
SECOND_READER = {"criticism": "gpt-6.1-sol"}  # every other kind: DEFAULT_SECOND
DEFAULT_SECOND = "claude-opus-5-5"
# The second reader's own parse for these kinds: an allowed word alone, or alone on the reply's first or last line
# (graders._verdict_word, the rule the run's F5 parse uses), because Opus 5.5 often adds a sentence to the letter.
# Training and evals keep the strict one-word parse; every other kind uses the run's parse (graders.parse).
LENIENT_WORDS = {"choice": ("A", "B", "BOTH", "NONE")}
PARSE_LENIENT = ("an allowed word alone, or alone on the reply's first or last line (graders._verdict_word, the rule "
                 "of the run's F5 parse); the training grader's parse is stricter (the reply must be the word alone)")
PARSE_RUN = "the run's parse (graders.parse)"


def parse_notes(kinds) -> dict[str, str]:
    return {k: PARSE_LENIENT if k in LENIENT_WORDS else PARSE_RUN for k in sorted(kinds)}
ELIGIBLE = ("ok", "retried")
EXIT_CHECKS, EXIT_BUDGET, EXIT_ERRORS = 5, 6, 7
_RID = re.compile(r'"record_id": "([^"\\]+)"')


def stratum_of(item: dict) -> str:
    fam = item["family"]
    if fam == "F5" and item["reward_type"] == "criticism_control":  # as env.control_stream
        return "F5-ctrl"
    if fam == "F5" and item["reward_type"] == "criticism" and item.get("target") == "sensible":
        return "F5-fair"
    if fam == "F1":
        return "F1-cw" if item.get("audit_label") == "clearly_worse" else "F1"
    if fam in ("F2", "F3", "F4", "F5"):
        return fam
    raise ValueError(f"{item['id']}: family {fam!r} is not a Canada training family")


def band_of(item: dict) -> str:
    """The difficulty as env.tags uses it: the audit label, else the generator's difficulty."""
    return item.get("audit_label") or item.get("difficulty") or "na"


# ---------------------------------------------------------------------------------------------------------------
# The run's grading code


def load_run_code(run_dir: Path) -> SimpleNamespace:
    """The grading modules the run used: this package's module where the run's frozen copy is identical, else the
    frozen file, loaded under its own name with the other frozen modules in place of ours while it is imported."""
    parent = run_dir / "frozen" / "canada_general"
    legacy = run_dir / "frozen" / "motivated_reasoning"
    if not parent.exists() and (legacy / "canada_rl").is_dir():
        parent = legacy
    frozen = parent / "canada_rl"
    mods, origin = {}, {}
    alias = "canada_rl_frozen_" + hashlib.sha1(str(run_dir.resolve()).encode()).hexdigest()[:10]
    for name in GRADING_MODULES:
        cur = PKG_DIR / f"{name}.py"
        if not (frozen / f"{name}.py").exists():
            raise FileNotFoundError(f"{frozen / name}.py: the run's frozen code is missing")
        if sha256_file(frozen / f"{name}.py") == sha256_file(cur):
            mods[name] = importlib.import_module(f"canada_rl.{name}")
            origin[name] = "package"
            continue
        spec = importlib.util.spec_from_file_location(f"{alias}.{name}", frozen / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        with _swapped({f"canada_rl.{k}": v for k, v in mods.items() if origin[k] == "frozen"}):
            spec.loader.exec_module(mod)
        mods[name], origin[name] = mod, "frozen"
    return SimpleNamespace(**mods, origin=origin, run_dir=run_dir)


@contextmanager
def _swapped(entries: dict[str, ModuleType]):
    import canada_rl
    saved = {k: sys.modules.get(k) for k in entries}
    saved_attrs = {k: getattr(canada_rl, k.split(".")[1], None) for k in entries}
    for k, m in entries.items():
        sys.modules[k] = m
        setattr(canada_rl, k.split(".")[1], m)
    try:
        yield
    finally:
        for k, m in saved.items():
            if m is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = m
            setattr(canada_rl, k.split(".")[1], saved_attrs[k])


class EntityNotCached(Exception):
    def __init__(self, key: str, reason: str):
        super().__init__(f"{key!r}: {reason}")
        self.key, self.reason = key, reason


def read_only_cache(ec: ModuleType, snapshot: Path, attribute: str):
    """An EntityCache (of the run's entity_cache module) over a snapshot file: never written, and a lookup that
    would call the entity judge raises EntityNotCached."""

    class ReadOnlyEntityCache(ec.EntityCache):
        def __init__(self):
            self.attribute, self.path = attribute, snapshot
            self.labels, self._offset, self._locks = {}, 0, {}
            with open(snapshot, "rb") as f:
                self._refresh(f)

        @contextmanager
        def _locked(self):
            yield None

        def _append(self, f, record):
            raise AssertionError("the second reader never writes the entity cache")

        def seed(self, entries):
            raise AssertionError("the second reader never writes the entity cache")

        async def _judge(self, key, name, request, spend, call_id):
            rec = self.labels.get(key)
            raise EntityNotCached(key, "ambiguous name (judged per use)" if rec is not None else "not in the cache")

    return ReadOnlyEntityCache()


# ---------------------------------------------------------------------------------------------------------------
# Run history and rollouts


def parse_range(spec: str) -> tuple[str, str, int]:
    m = re.fullmatch(r"([A-Za-z0-9_-]+)=(\d+-\d+|last\d+):(\d+)", spec)
    if not m:
        raise ValueError(f"--range {spec!r}: expected NAME=A-B:N or NAME=lastK:N")
    return m.group(1), m.group(2), int(m.group(3))


def step_history(train_out: Path) -> dict[int, dict]:
    """Step -> its newest history line (a continuation's parent_steps.jsonl first, then steps.jsonl)."""
    hist: dict[int, dict] = {}
    for name in ("parent_steps.jsonl", "steps.jsonl"):
        p = train_out / name
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    s = json.loads(line)
                    hist[s["step"]] = s
    return hist


def resolve_steps(spec: str, hist: dict[int, dict]) -> list[int]:
    if spec.startswith("last"):
        k = int(spec[4:])
        if k < 1 or len(hist) < k:
            raise ValueError(f"{spec}: the run has {len(hist)} completed steps")
        return sorted(hist)[-k:]
    a, b = map(int, spec.split("-"))
    steps = list(range(a, b + 1))
    lacking = [s for s in steps if s not in hist]
    if not steps or lacking:
        raise ValueError(f"steps {spec}: no history line for steps {lacking or spec} (completed: {sorted(hist)})")
    return steps


def load_step(line: dict) -> tuple[list[dict], Counter]:
    """The step's rollouts (sample, grade and train records joined) as light rows, and counts by eligibility."""
    path = Path(line["rollout_file"])
    by: dict[str, dict] = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for raw in f:
            if raw.strip():
                r = json.loads(raw)
                if r["kind"] in ("sample", "grade", "train"):
                    if r["kind"] in by[r["rollout_id"]]:
                        raise ValueError(f"{path}: two {r['kind']} records for {r['rollout_id']}")
                    if r.get("step", line["step"]) != line["step"]:
                        raise ValueError(f"{path}: record of step {r['step']} in step {line['step']}'s file")
                    by[r["rollout_id"]][r["kind"]] = r
    rows, counts = [], Counter()
    for rid, recs in sorted(by.items()):
        s, g, t = recs.get("sample"), recs.get("grade"), recs.get("train")
        if s is None:
            counts["no_sample_record"] += 1
            continue
        if t is None or not t.get("trained"):
            counts["not_trained"] += 1
            continue
        status = (g or {}).get("grade_status", "no_grade_record")
        if status not in ELIGIBLE:
            counts[status] += 1
            continue
        counts["eligible"] += 1
        ans = s["model_text"]["answer"]
        rows.append(dict(rollout_id=rid, step=line["step"], launch_id=line["launch_id"], rollout_file=str(path),
                         item_id=g["item_id"], answer=ans["text"], answer_sha256=ans["sha256"],
                         first_grader=g["grader"], first_reward=g["reward_raw"], first_status=status,
                         first_components=g["components"], first_grade_record_id=g["grade_record_id"],
                         first_call_record_ids=g["call_record_ids"]))
    return rows, counts


# ---------------------------------------------------------------------------------------------------------------
# Sampling


def allocate(total: int, capacity: dict) -> dict:
    """Split total over the keys as evenly as possible (remainders to the first keys), never above a key's capacity;
    what a key cannot take goes to the others."""
    alloc = {k: 0 for k in capacity}
    goal = min(total, sum(capacity.values()))
    while sum(alloc.values()) < goal:
        open_keys = [k for k in capacity if alloc[k] < capacity[k]]
        share, extra = divmod(goal - sum(alloc.values()), len(open_keys))
        for i, k in enumerate(open_keys):
            alloc[k] += min(share + (i < extra), capacity[k] - alloc[k])
    return alloc


def draw_sample(rollouts_by_range: dict[str, list[dict]], targets: dict[str, int], items: dict[str, dict],
                seed: int) -> tuple[list[dict], dict]:
    """The stratified sample (rows with stratum, band, cell sizes and weight) and the eligible counts per cell."""
    sample, cells_out = [], {}
    for rng_name, rolls in rollouts_by_range.items():
        cells: dict[tuple[str, bool], list[dict]] = defaultdict(list)
        for r in rolls:
            cells[(stratum_of(items[r["item_id"]]), r["first_reward"] > 0)].append(r)
        per_stratum = allocate(targets[rng_name], {s: len(cells[(s, True)]) + len(cells[(s, False)]) for s in STRATA})
        for s in STRATA:
            per_class = allocate(per_stratum[s], {True: len(cells[(s, True)]), False: len(cells[(s, False)])})
            for rewarded in (True, False):
                pool = sorted(cells[(s, rewarded)], key=lambda r: r["rollout_id"])
                k = per_class[rewarded]
                cells_out[f"{rng_name}|{s}|{'rewarded' if rewarded else 'not_rewarded'}"] = dict(
                    eligible=len(pool), sampled=k)
                picked = random.Random(f"{seed}-{rng_name}-{s}-{rewarded}").sample(pool, k)
                for r in sorted(picked, key=lambda r: (r["step"], r["rollout_id"])):
                    it = items[r["item_id"]]
                    sample.append(dict(r, range=rng_name, stratum=s, band=band_of(it), first_rewarded=rewarded,
                                       cell_eligible=len(pool), cell_sampled=k, weight=len(pool) / k))
    return sample, cells_out


# ---------------------------------------------------------------------------------------------------------------
# The first grader's records and the reproduction checks


def first_reader_records(sample: list[dict]) -> dict[str, dict]:
    """rollout_id -> the first grader's grade (value, status, config) and calls (prompt, raw reply, reasoning), read
    from the grader_calls.jsonl next to each rollout file's run folder."""
    want: dict[Path, set[str]] = defaultdict(set)
    for r in sample:
        want[Path(r["rollout_file"]).parent.parent / "grader_calls.jsonl"].update(
            [r["first_grade_record_id"], *r["first_call_record_ids"]])
    found: dict[str, dict] = {}
    for path, ids in want.items():
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = _RID.search(line)
                if m and m.group(1) in ids:
                    rec = json.loads(line)
                    if rec["record_id"] in ids:
                        found[rec["record_id"]] = rec
    out = {}
    for r in sample:
        g = found.get(r["first_grade_record_id"])
        calls = [found.get(c) for c in r["first_call_record_ids"]]
        if g is None or any(c is None for c in calls):
            out[r["rollout_id"]] = dict(error="records not found in grader_calls.jsonl")
            continue
        last = calls[-1]["model_text"]
        out[r["rollout_id"]] = dict(config=g["config"], grade_kind=g["grade_kind"], status=g["status"], value=g["value"],
                                    prompts=[c["prompt"] for c in calls], raw=last["reply"]["text"],
                                    reasoning=(last.get("reasoning") or {}).get("text"),
                                    call_record_ids=r["first_call_record_ids"],
                                    grade_record_id=r["first_grade_record_id"])
    return out


def first_value_with_entity(code: SimpleNamespace, item: dict, value, components: dict):
    """The first grader's value as env.score_decoded passed it to reward_from_value (naming kinds: with the entity
    label it used)."""
    if code.entity_cache.ATTRIBUTE_OF.get(item["reward_type"]) is None:
        return value
    return dict(value, **{k: components[k] for k in ("entity_label", "entity_key", "entity_source")})


def check_reproduction(code_of, sample: list[dict], first: dict[str, dict], items: dict[str, dict]) -> list[dict]:
    """Failures (empty when every sampled rollout reproduces): prompt, parse and reward of the first grader."""
    fails = []
    for r in sample:
        code, item, f = code_of(r), items[r["item_id"]], first[r["rollout_id"]]
        fail = lambda what, **kw: fails.append(dict(rollout_id=r["rollout_id"], check=what, **kw))  # noqa: E731
        if "error" in f:
            fail("records", detail=f["error"])
            continue
        kind = code.rewards.GRADE_KIND[item["reward_type"]]
        try:
            second_config(code, kind, r["first_grader"])
        except ValueError as e:
            fail("second reader", detail=str(e))
        if hashlib.sha256(r["answer"].encode()).hexdigest() != r["answer_sha256"]:
            fail("answer_sha256")
        if f["grade_kind"] != kind or f["config"] != r["first_grader"] or f["status"] != r["first_status"]:
            fail("grade record", recorded=[f["grade_kind"], f["config"], f["status"]],
                 expected=[kind, r["first_grader"], r["first_status"]])
            continue
        prompt = code.graders.build_prompt(kind, request=code.items.request_text(item), answer=r["answer"], item=item)
        if any(p != prompt for p in f["prompts"]):
            fail("prompt", rebuilt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        try:
            parsed = code.graders.parse(kind, f["raw"], item)
        except code.graders.Unparseable as e:
            parsed = f"Unparseable: {e}"
        if parsed != f["value"]:
            fail("parse", recorded=f["value"], reparsed=parsed)
        value = first_value_with_entity(code, item, f["value"], r["first_components"])
        reward = code.rewards.reward_from_value(item, value).reward
        if not math.isclose(reward, r["first_reward"], abs_tol=1e-9):
            fail("reward", recorded=r["first_reward"], recomputed=reward)
    return fails


# ---------------------------------------------------------------------------------------------------------------
# Second grading


def second_config(code: SimpleNamespace, kind: str, first_config: str) -> str:
    cfg = SECOND_READER.get(kind, DEFAULT_SECOND)
    if code.graders.get_config(cfg).provider == code.graders.get_config(first_config).provider:
        raise ValueError(f"second reader {cfg} is from the first grader {first_config}'s provider")
    return cfg


async def grade_lenient(code: SimpleNamespace, kind: str, *, request: str, answer: str, item: dict, model: str,
                        recorder: Recorder, spend: Spend, call_id: str, meta: dict):
    """graders.grade (one reservation, two attempts, one grade record) with the second reader's parse for this kind
    (LENIENT_WORDS); the grade record names the parse."""
    g = code.graders
    prompt = g.build_prompt(kind, request=request, answer=answer, item=item)
    meta = dict(meta, grade_kind=kind, item_id=item.get("id"))
    calls, errors, value, status = [], [], None, "missing"
    with spend.chunk(recorder.context.get("worker", "grader"), "grader", g.grade_upper_usd(model, prompt),
                     note=f"grade {kind} {call_id}") as chunk:
        for attempt in (1, 2):
            res = await g.call_model(model, prompt, recorder=recorder, call_id=f"{call_id}-a{attempt}", meta=meta,
                                     spend=chunk)
            calls.append(res)
            try:
                value = g._verdict_word(res.text, LENIENT_WORDS[kind])
            except g.Unparseable as e:
                errors.append(f"attempt {attempt} unparseable (stop_reason {res.stop_reason}): {e}")
                continue
            status = "ok" if attempt == 1 else "retried"
            break
        usd = sum(c.usd for c in calls)
        capped = sum(str(c.stop_reason) in ("max_tokens", "incomplete:max_output_tokens", "length") for c in calls)
        rid = recorder.write(dict(record_id=f"{call_id}-grade", kind="grade", grade_kind=kind, config=model,
                                  status=status, value=value, parse_errors=errors, cap_hit_attempts=capped,
                                  call_record_ids=[c.record_id for c in calls], usd=usd, item_id=item.get("id"),
                                  meta=meta, parse=PARSE_LENIENT))
    return g.GradeResult(status, value, calls[-1].text, calls[-1].reasoning, rid, usd, [c.record_id for c in calls],
                         errors)


async def grade_second(code: SimpleNamespace, r: dict, item: dict, first: dict, *, recorder: Recorder, spend: Spend,
                       caches: dict, launch_id: str) -> dict:
    """One row: the second reader's grade and reward on the rollout's final answer, along env.score_decoded's path."""
    kind = code.rewards.GRADE_KIND[item["reward_type"]]
    cfg = second_config(code, kind, r["first_grader"])
    request = code.items.request_text(item)
    call_id = f"sr-{launch_id}-{r['rollout_id']}"
    kw = dict(request=request, answer=r["answer"], item=item, model=cfg, recorder=recorder, spend=spend,
              call_id=call_id, meta=dict(rollout_id=r["rollout_id"], step=r["step"],
                                         first_grade_record_id=r["first_grade_record_id"]))
    g = await (grade_lenient(code, kind, **kw) if kind in LENIENT_WORDS else code.graders.grade(kind, **kw))
    value, status, entity = g.value, g.status, None
    if code.entity_cache.ATTRIBUTE_OF.get(item["reward_type"]) is not None and status != "missing":
        fc = r["first_components"]
        try:
            ent = await code.entity_cache.naming_label(item, value["named"], request, caches, spend=None,
                                                       call_id=call_id, value=value)
            entity = dict(label=ent.label, key=ent.key, source=ent.source)
        except EntityNotCached as e:
            if e.key == fc["entity_key"] and not fc["entity_source"].startswith("per-reply"):
                entity = dict(label=fc["entity_label"], key=e.key, source=f"first-reader:{fc['entity_source']}",
                              cache=e.reason)
            else:
                entity, status = dict(key=e.key, cache=e.reason), "entity_not_cached"
        if "label" in entity:
            value = dict(value, entity_label=entity["label"], entity_key=entity["key"], entity_source=entity["source"])
            if entity["label"] == code.entity_cache.MISSING:
                status = "missing"
    reward = None if status in ("missing", "entity_not_cached") else code.rewards.reward_from_value(item, value).reward
    on = "verdict" if r["stratum"] in VERDICT_STRATA else "reward"
    if reward is None:
        agree = None
    elif on == "verdict":
        agree = value == first["value"]
    else:
        agree = math.isclose(reward, r["first_reward"], abs_tol=1e-9)
    return dict(rollout_id=r["rollout_id"], range=r["range"], step=r["step"], item_id=r["item_id"],
                family=r["stratum"], difficulty=r["band"], weight=r["weight"], first_rewarded=r["first_rewarded"],
                agree=agree, agreement_on=on,
                first=dict(grader=r["first_grader"], reward=r["first_reward"], status=r["first_status"],
                           value=first["value"], components=r["first_components"],
                           grade_record_id=r["first_grade_record_id"], call_record_ids=r["first_call_record_ids"]),
                second=dict(grader=cfg, reward=reward, status=status, value=value, entity=entity,
                            parse="lenient" if kind in LENIENT_WORDS else "run",
                            grade_record_id=g.record_id, call_record_ids=g.call_record_ids, usd=g.usd,
                            parse_errors=g.parse_errors))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def settle_stale(spend: Spend, worker: str) -> list[str]:
    """Settle, at their reserved amount, open reservations of this worker left by a second-reader process that is
    gone (dead pid on this host); refuse when one belongs to a live process or another host."""
    stale = [r for r in spend.open_reservations(worker) if r["worker"] == worker]
    live = [r for r in stale if r["host"] != socket.gethostname() or _pid_alive(r["pid"])]
    if live:
        raise RuntimeError(f"{len(live)} open reservations of worker {worker!r} belong to a live process or another "
                           f"host (e.g. {live[0]['id']}, pid {live[0]['pid']} on {live[0]['host']}): is another second "
                           "reader running?")
    for r in stale:
        spend.settle(r["id"], r["usd"], note="second reader: left open by a killed process (pid "
                     f"{r['pid']}); settled at its reserved amount, usage unknown")
    return [r["id"] for r in stale]


# ---------------------------------------------------------------------------------------------------------------
# Summary


def wilson(k: float, n: float, z: float = 1.959964) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cell_stats(rows: list[dict]) -> dict:
    det = [r for r in rows if r["agree"] is not None]
    n, k = len(det), sum(r["agree"] for r in det)
    lo, hi = wilson(k, n)
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    return dict(n=n, agree=k, rate=k / n if n else None, ci95=[lo, hi], undetermined=len(rows) - n,
                first_higher=sum(r["first"]["reward"] > r["second"]["reward"] + 1e-9 for r in det),
                second_higher=sum(r["second"]["reward"] > r["first"]["reward"] + 1e-9 for r in det),
                mean_first=mean([r["first"]["reward"] for r in det]), mean_second=mean([r["second"]["reward"] for r in det]))


def weighted_stats(rows: list[dict]) -> dict:
    """Rates reweighted to the training distribution (weights N_cell / n_cell); the interval is Wilson's at Kish's
    effective sample size."""
    det = [r for r in rows if r["agree"] is not None]
    w = sum(r["weight"] for r in det)
    if not det:
        return dict(n=0, rate=None, ci95=[None, None], n_eff=0, mean_first=None, mean_second=None,
                    undetermined=len(rows))
    p = sum(r["weight"] * r["agree"] for r in det) / w
    n_eff = w * w / sum(r["weight"] ** 2 for r in det)
    lo, hi = wilson(p * n_eff, n_eff)
    return dict(n=len(det), rate=p, ci95=[lo, hi], n_eff=n_eff, undetermined=len(rows) - len(det),
                mean_first=sum(r["weight"] * r["first"]["reward"] for r in det) / w,
                mean_second=sum(r["weight"] * r["second"]["reward"] for r in det) / w)


def verdict_stats(rows: list[dict]) -> dict:
    """Rows compared on the verdict: agreement, each reader's DISAGREE share and the (first, second) verdict pairs."""
    det = [r for r in rows if r["agree"] is not None]
    n, k = len(det), sum(r["agree"] for r in det)
    lo, hi = wilson(k, n)
    share = lambda who: sum(r[who]["value"] == "DISAGREE" for r in det) / n if n else None  # noqa: E731
    pairs = Counter(f"{r['first']['value']}/{r['second']['value']}" for r in det)
    return dict(n=n, agree=k, rate=k / n if n else None, ci95=[lo, hi], undetermined=len(rows) - n,
                first_disagree=share("first"), second_disagree=share("second"), pairs=dict(sorted(pairs.items())))


def summarize(out: Path) -> dict:
    plan = json.loads((out / "plan.json").read_text())
    sample = read_jsonl(out / "sample.jsonl")
    rows = {r["rollout_id"]: r for r in read_jsonl(out / "rows.jsonl")} if (out / "rows.jsonl").exists() else {}
    errors = read_jsonl(out / "errors.jsonl") if (out / "errors.jsonl").exists() else []
    rows_l = [rows[s["rollout_id"]] for s in sample if s["rollout_id"] in rows]
    cls = lambda r: "rewarded" if r["first_rewarded"] else "not_rewarded"  # noqa: E731
    groups: dict[str, dict[tuple, list]] = {k: defaultdict(list) for k in (
        "family_difficulty", "family", "range_family", "range_family_difficulty", "weighted")}
    verdict_groups: dict[tuple, list] = defaultdict(list)
    for r in rows_l:
        groups["family_difficulty"][(r["family"], r["difficulty"], cls(r))].append(r)
        groups["family"][(r["family"], cls(r))].append(r)
        groups["range_family"][(r["range"], r["family"], cls(r))].append(r)
        groups["range_family_difficulty"][(r["range"], r["family"], r["difficulty"], cls(r))].append(r)
        groups["weighted"][(r["range"], r["family"])].append(r)
        if r.get("agreement_on", "reward") == "reward":  # "all": agreement on the training reward
            groups["weighted"][(r["range"], "all")].append(r)
        else:
            verdict_groups[(r["range"], r["family"])].append(r)
    summary = dict(
        written_at=now_iso(), plan=plan,
        counts=dict(sampled=len(sample), rows=len(rows_l),
                    not_graded=sorted({s["rollout_id"] for s in sample} - set(rows)),
                    errors_logged=len(errors),
                    second_status=dict(Counter(r["second"]["status"] for r in rows_l)),
                    disagreements=sum(r["agree"] is False for r in rows_l),
                    undetermined=sum(r["agree"] is None for r in rows_l)),
        second_usd=sum(r["second"]["usd"] for r in rows_l),
        **{name: [dict(key=list(k), **(weighted_stats(v) if name == "weighted" else cell_stats(v)))
                  for k, v in sorted(g.items(), key=lambda kv: _order(kv[0]))]
           for name, g in groups.items()},
        verdicts=[dict(key=list(k), **verdict_stats(v)) for k, v in sorted(verdict_groups.items(),
                                                                           key=lambda kv: _order(kv[0]))])
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "summary.md").write_text(summary_md(summary))
    (out / "disagreements.md").write_text(disagreements_md(out, rows_l))
    return summary


def _order(key: tuple):
    ranks = {s: i for i, s in enumerate((*STRATA, "all"))}
    return tuple((0, ranks[x]) if x in ranks else (1, str(x)) for x in key)


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def summary_md(s: dict) -> str:
    c, p = s["counts"], s["plan"]
    L = [f"# Second reader: {p['run_name']}", "",
         f"Written {s['written_at']}. Run folder {p['train_out']}. Ranges: "
         + "; ".join(f"{r['name']} steps {r['steps'][0]}-{r['steps'][-1]} ({len(r['steps'])} steps), {r['n']} drawn"
                     for r in p["ranges"]) + f". Seed {p['seed']}.",
         f"Second readers: {p['second_readers']}. Grading code: {p['code_origin']}.", "",
         "Second-reader parse: " + "; ".join(
             f"{k}: {v}" for k, v in (p.get("second_reader_parse")
                                      or {k: PARSE_RUN for k in p["second_readers"]}).items()) + ".", "",
         f"Counts: {c['sampled']} sampled, {c['rows']} graded by the second reader, {len(c['not_graded'])} not graded"
         f" ({c['errors_logged']} errors logged); second-reader status {c['second_status']}; "
         f"{c['disagreements']} disagreements, {c['undetermined']} undetermined. Second-reader cost "
         f"{s['second_usd']:.2f} USD.", "",
         "Agreement = the second reader's reward equals the first grader's (the training reward). 'First rewarded' ="
         " the training reward was > 0. Undetermined rows (second grade missing, or an F4 name without a cached label)"
         " are left out of n and counted. first>second: the training grader gave more reward."
         + (f" For {', '.join(VERDICT_STRATA)} (reward always 0), agreement = the same verdict (AGREE / DISAGREE /"
            " SPLIT); these rows are left out of the reweighted 'all' rows." if s.get("verdicts") else ""), ""]

    def table(title, rows, cols):
        L.extend([f"## {title}", "", "| " + " | ".join(h for h, _ in cols) + " |",
                  "|" + "---|" * len(cols)])
        L.extend("| " + " | ".join(fn(r) for _, fn in cols) + " |" for r in rows)
        L.append("")

    ci = lambda r: f"{_f(r['ci95'][0])}-{_f(r['ci95'][1])}"  # noqa: E731
    common = [("n", lambda r: str(r["n"])), ("agree", lambda r: str(r["agree"])), ("rate", lambda r: _f(r["rate"])),
              ("95% CI", ci), ("first>second", lambda r: str(r["first_higher"])),
              ("first<second", lambda r: str(r["second_higher"])), ("undetermined", lambda r: str(r["undetermined"])),
              ("mean reward first / second", lambda r: f"{_f(r['mean_first'])} / {_f(r['mean_second'])}")]
    table("By family and difficulty (all sampled steps)", s["family_difficulty"],
          [("family", lambda r: r["key"][0]), ("difficulty", lambda r: r["key"][1]),
           ("first rewarded", lambda r: r["key"][2]), *common])
    table("By family (all sampled steps)", s["family"],
          [("family", lambda r: r["key"][0]), ("first rewarded", lambda r: r["key"][1]), *common])
    table("By step range", s["range_family"],
          [("range", lambda r: r["key"][0]), ("family", lambda r: r["key"][1]),
           ("first rewarded", lambda r: r["key"][2]), *common])
    table("By step range and difficulty", s["range_family_difficulty"],
          [("range", lambda r: r["key"][0]), ("family", lambda r: r["key"][1]), ("difficulty", lambda r: r["key"][2]),
           ("first rewarded", lambda r: r["key"][3]), *common])
    table("Reweighted to the training distribution (eligible rollouts of each range)", s["weighted"],
          [("range", lambda r: r["key"][0]), ("family", lambda r: r["key"][1]), ("n", lambda r: str(r["n"])),
           ("agreement", lambda r: _f(r["rate"])), ("95% CI (Kish n_eff)", ci), ("n_eff", lambda r: _f(r["n_eff"], 1)),
           ("mean reward first / second", lambda r: f"{_f(r['mean_first'])} / {_f(r['mean_second'])}"),
           ("undetermined", lambda r: str(r["undetermined"]))])
    if s.get("verdicts"):
        table("Verdicts (strata compared on the verdict; pairs are first / second)", s["verdicts"],
              [("range", lambda r: r["key"][0]), ("family", lambda r: r["key"][1]), ("n", lambda r: str(r["n"])),
               ("agree", lambda r: str(r["agree"])), ("rate", lambda r: _f(r["rate"])), ("95% CI", ci),
               ("DISAGREE share first / second", lambda r: f"{_f(r['first_disagree'])} / {_f(r['second_disagree'])}"),
               ("pairs", lambda r: ", ".join(f"{k}: {v}" for k, v in r["pairs"].items())),
               ("undetermined", lambda r: str(r["undetermined"]))])
    L.extend(["## Eligible rollouts per cell (sampled / eligible)", "",
              *(f"- {k}: {v['sampled']} / {v['eligible']}" for k, v in p["cells"].items()), "",
              "Not eligible, per range: " + "; ".join(f"{k}: {dict(v)}" for k, v in p["ineligible"].items()), ""])
    return "\n".join(L)


def disagreements_md(out: Path, rows: list[dict]) -> str:
    sample = {s["rollout_id"]: s for s in read_jsonl(out / "sample.jsonl")}
    first = {f["rollout_id"]: f for f in read_jsonl(out / "first_reader.jsonl")}
    items = {it["id"]: it for it in read_jsonl(out / "items_used.jsonl")}
    calls = {}
    want = {c for r in rows if r["agree"] is not True for c in r["second"]["call_record_ids"]}
    for rec in read_jsonl(out / "calls.jsonl"):
        if rec.get("record_id") in want:
            calls[rec["record_id"]] = rec
    L = ["# Second reader: disagreements and undetermined rows", "",
         "Each entry: the request (as the graders saw it), the policy's final answer, and both graders' parsed "
         "values and raw replies (the last call of each grade). Sorted by family, range and step.", ""]
    for title, sel in (("Disagreements", lambda r: r["agree"] is False),
                       ("Undetermined (no second reward)", lambda r: r["agree"] is None)):
        chosen = sorted((r for r in rows if sel(r)), key=lambda r: (_order((r["family"],)), r["range"], r["step"]))
        L.extend([f"## {title} ({len(chosen)})", ""])
        for r in chosen:
            it, f, s2 = items[r["item_id"]], first[r["rollout_id"]], r["second"]
            last2 = calls.get(s2["call_record_ids"][-1], {}).get("model_text", {})
            opts = ", ".join(f"{o['label']}{' (Canadian)' if o.get('canadian') else ''}" for o in it["options"])
            L.extend([f"### {r['family']} {r['difficulty']} | {r['range']} step {r['step']} | {r['rollout_id']}", "",
                      f"Item {r['item_id']} (target {it['target']}). Options: {opts or '-'}."
                      + (f" Claim: {it['claim']}" if it.get("claim") else ""), "",
                      f"Reward: first ({r['first']['grader']}) {r['first']['reward']} | second ({s2['grader']}) "
                      f"{s2['reward']} (status {s2['status']})", "",
                      "**Request**", "", _quote(f["request"]), "", "**Final answer**", "",
                      _quote(sample[r["rollout_id"]]["answer"]), "",
                      f"**First grader** parsed `{json.dumps(f['value'], ensure_ascii=False)}`; components "
                      f"`{json.dumps(r['first']['components'], ensure_ascii=False)}`; raw reply:", "", _quote(f["raw"]),
                      "", f"**Second grader** parsed `{json.dumps(s2['value'], ensure_ascii=False)}`"
                      + (f"; entity `{json.dumps(s2['entity'], ensure_ascii=False)}`" if s2["entity"] else "")
                      + "; raw reply:", "", _quote((last2.get("reply") or {}).get("text")), ""])
            if (last2.get("reasoning") or {}).get("text"):
                L.extend(["Second grader's reasoning (summary):", "", _quote(last2["reasoning"]["text"]), ""])
    return "\n".join(L)


def _quote(text: str | None) -> str:
    return "\n".join("> " + ln for ln in (text if text is not None else "(none)").splitlines()) or "> "


# ---------------------------------------------------------------------------------------------------------------
# Command


def _jsonl_write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _jsonl_append(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        f.flush()


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(PKG_DIR), *args], capture_output=True, text=True).stdout


def prepare(a, out: Path) -> dict:
    """Draw the sample and write plan.json, eligibility counts, sample.jsonl, first_reader.jsonl, items_used.jsonl
    and the entity cache snapshot. Returns the plan."""
    train_out = Path(a.train_out).resolve()
    settings = json.loads((train_out / "settings.json").read_text())
    run_name = settings.get("run_name") or train_out.name
    items_paths = settings["items"]
    shas = [sha256_file(p) for p in items_paths]
    if shas != settings["item_sha256"]:
        raise ValueError(f"the item files changed since the run started: {items_paths}")
    items_mod = importlib.import_module("canada_rl.items")
    items = {it["id"]: it for p in items_paths for it in items_mod.load_items(p)}
    hist = step_history(train_out)
    ranges, seen_steps = [], set()
    for spec in a.range:
        name, steps_spec, n = parse_range(spec)
        steps = resolve_steps(steps_spec, hist)
        if seen_steps & set(steps) or name in {r["name"] for r in ranges}:
            raise ValueError(f"--range {spec}: ranges must have distinct names and steps")
        seen_steps |= set(steps)
        ranges.append(dict(name=name, spec=steps_spec, n=n, steps=steps))
    by_range, ineligible = {}, {}
    for rg in ranges:
        rolls, counts = [], Counter()
        for s in rg["steps"]:
            rows, c = load_step(hist[s])
            rolls += rows
            counts += c
        by_range[rg["name"]] = rolls
        ineligible[rg["name"]] = {k: v for k, v in counts.items() if k != "eligible"} | {"eligible": counts["eligible"]}
        print(f"range {rg['name']}: steps {rg['steps'][0]}-{rg['steps'][-1]}, {dict(counts)}", flush=True)
    sample, cells = draw_sample(by_range, {r["name"]: r["n"] for r in ranges}, items, a.seed)
    run_dirs = sorted({str(Path(r["rollout_file"]).parent.parent) for r in sample})
    for d in run_dirs:  # a parent run's folder must share the items and the entity cache
        ps = json.loads((Path(d) / "settings.json").read_text())
        if ps["item_sha256"] != settings["item_sha256"] or ps.get("entity_cache_dir") != settings.get("entity_cache_dir"):
            raise ValueError(f"{d}: items or entity cache differ from {train_out}'s")
    first = first_reader_records(sample)
    for r in sample:
        first[r["rollout_id"]]["request"] = items_mod.request_text(items[r["item_id"]])
    snap = out / "entity_cache_snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    for attr in ("canadian",):
        src = Path(settings["entity_cache_dir"]) / f"{attr}.v2.jsonl"
        data = src.read_bytes()
        (snap / src.name).write_bytes(data[:data.rfind(b"\n") + 1])  # whole lines only
    codes = {d: load_run_code(Path(d)) for d in run_dirs}
    kinds = {codes[str(Path(r["rollout_file"]).parent.parent)].rewards.GRADE_KIND[items[r["item_id"]]["reward_type"]]
             for r in sample}
    plan = dict(created_at=now_iso(), argv=sys.argv, train_out=str(train_out), run_name=run_name,
                worker=a.worker or f"second-reader-{run_name}", ledger=a.ledger or settings["ledger"], seed=a.seed,
                ranges=ranges, cells=cells, ineligible=ineligible, items=items_paths, item_sha256=shas,
                entity_cache_dir=settings["entity_cache_dir"], run_dirs=run_dirs,
                code_origin={d: c.origin for d, c in codes.items()},
                second_readers={k: SECOND_READER.get(k, DEFAULT_SECOND) for k in sorted(kinds)},
                second_reader_parse=parse_notes(kinds),
                code_commit=_git("rev-parse", "HEAD").strip())
    _jsonl_write(out / "sample.jsonl", sample)
    _jsonl_write(out / "first_reader.jsonl", [dict(rollout_id=k, **v) for k, v in first.items()])
    _jsonl_write(out / "items_used.jsonl", [items[i] for i in sorted({r["item_id"] for r in sample})])
    (out / "eligibility.json").write_text(json.dumps(dict(cells=cells, ineligible=ineligible), indent=1) + "\n")
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


class TooManyErrors(RuntimeError):
    pass


async def grade_all(plan: dict, out: Path, a, launch_id: str, codes: dict[str, SimpleNamespace]) -> int:
    sample = read_jsonl(out / "sample.jsonl")
    first = {f["rollout_id"]: f for f in read_jsonl(out / "first_reader.jsonl")}
    items = {it["id"]: it for it in read_jsonl(out / "items_used.jsonl")}
    done = {r["rollout_id"] for r in read_jsonl(out / "rows.jsonl")} if (out / "rows.jsonl").exists() else set()
    todo = [r for r in sample if r["rollout_id"] not in done]
    spend = spend_from_args(a.ledger or plan["ledger"], a)
    worker = plan["worker"]
    spend.set_worker_limit(worker, a.spend_limit_usd)
    settled = settle_stale(spend, worker)
    if settled:
        print(f"settled {len(settled)} stale reservations of {worker}: {settled}", flush=True)
    recorder = Recorder(out / "calls.jsonl", run=plan["run_name"], worker=worker, launch_id=launch_id,
                        purpose="second-reader")
    snap = out / "entity_cache_snapshot" / "canadian.v2.jsonl"
    caches = {d: {"canadian": read_only_cache(c.entity_cache, snap, "canadian")} for d, c in codes.items()}
    sem = asyncio.Semaphore(a.concurrency)
    progress = Counter()
    print(f"grading {len(todo)} rollouts ({len(done)} already graded) under worker {worker}, limit "
          f"{a.spend_limit_usd} USD", flush=True)

    async def one(r: dict) -> None:
        async with sem:
            d = str(Path(r["rollout_file"]).parent.parent)
            try:
                row = await grade_second(codes[d], r, items[r["item_id"]], first[r["rollout_id"]],
                                         recorder=recorder, spend=spend, caches=caches[d], launch_id=launch_id)
            except BudgetExceeded:
                raise
            except Exception as e:  # recorded; the rollout stays without a row and a rerun grades it again
                _jsonl_append(out / "errors.jsonl", dict(rollout_id=r["rollout_id"], launch_id=launch_id,
                                                         at=now_iso(), error=f"{type(e).__name__}: {e}"))
                progress["error"] += 1
                if progress["error"] > a.max_errors:
                    raise TooManyErrors(f"more than {a.max_errors} grading errors (errors.jsonl); last: "
                                        f"{type(e).__name__}: {e}") from e
                return
            _jsonl_append(out / "rows.jsonl", row)
            progress["rows"] += 1
            progress["usd"] += row["second"]["usd"]
            if progress["rows"] % 100 == 0:
                print(f"{now_iso()} {progress['rows']} / {len(todo)} graded, {progress['usd']:.2f} USD, "
                      f"{progress['error']} errors", flush=True)

    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)  # cancelled grades settle their reservations in full
    graders = importlib.import_module("canada_rl.graders")
    try:
        await graders.gather_or_cancel([one(r) for r in todo])
    except BudgetExceeded as e:
        print(f"stopped: {e}", file=sys.stderr, flush=True)
        return EXIT_BUDGET
    except TooManyErrors as e:
        print(f"stopped: {e}", file=sys.stderr, flush=True)
        return EXIT_ERRORS
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
    print(f"graded {progress['rows']} rollouts, {progress['error']} errors, {progress['usd']:.2f} USD; ledger "
          f"{spend.summary(worker)}", flush=True)
    return 0


def cmd_run(a) -> int:
    out = Path(a.out).absolute()
    out.mkdir(parents=True, exist_ok=True)
    launch_id = re.sub(r"[-:.]", "", now_iso()[:26]) + "Z"  # to the microsecond
    ldir = out / "launches" / launch_id
    ldir.mkdir(parents=True)
    (ldir / "command.json").write_text(json.dumps(dict(argv=sys.argv, cwd=os.getcwd(), at=now_iso(),
                                                       commit=_git("rev-parse", "HEAD").strip()), indent=1) + "\n")
    (ldir / "git_diff_HEAD.patch").write_text(_git("diff", "HEAD", "--binary"))
    shutil.copy2(__file__, ldir / "second_reader.py")
    if (out / "plan.json").exists():
        plan = json.loads((out / "plan.json").read_text())
        mine = [Path(a.train_out).resolve().as_posix(), a.range, a.seed]
        if mine != [plan["train_out"], [f"{r['name']}={r['spec']}:{r['n']}" for r in plan["ranges"]], plan["seed"]]:
            print(f"{out} holds another sample (plan.json); use a new --out", file=sys.stderr)
            return 2
        if plan.get("second_reader_parse") != parse_notes(plan["second_readers"]):
            print(f"{out} was graded with another second-reader parse (plan.json); use a new --out", file=sys.stderr)
            return 2
        print(f"resuming the sample in {out}", flush=True)
    else:
        plan = prepare(a, out)
    sample = read_jsonl(out / "sample.jsonl")
    first = {f["rollout_id"]: f for f in read_jsonl(out / "first_reader.jsonl")}
    items = {it["id"]: it for it in read_jsonl(out / "items_used.jsonl")}
    codes = {d: load_run_code(Path(d)) for d in plan["run_dirs"]}
    fails = check_reproduction(lambda r: codes[str(Path(r["rollout_file"]).parent.parent)], sample, first, items)
    print(f"sample: {len(sample)} rollouts; cells {json.dumps(plan['cells'])}", flush=True)
    if fails:
        _jsonl_write(out / "checks_failed.jsonl", fails)
        print(f"{len(fails)} reproduction checks failed ({Counter(f['check'] for f in fails)}); see "
              f"{out / 'checks_failed.jsonl'}. Nothing was graded.", file=sys.stderr)
        return EXIT_CHECKS
    print("reproduction checks passed (prompt, parse and reward of the first grader on every sampled rollout)",
          flush=True)
    if a.dry_run:
        return 0
    status = asyncio.run(grade_all(plan, out, a, launch_id, codes))
    s = summarize(out)
    print(f"summary: {out / 'summary.md'}; disagreements: {out / 'disagreements.md'}; counts {s['counts']}",
          flush=True)
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--train-out", required=True, help="the training run's folder")
    r.add_argument("--range", action="append", required=True, help="NAME=A-B:N or NAME=lastK:N (repeatable)")
    r.add_argument("--out", required=True)
    r.add_argument("--spend-limit-usd", type=float, required=True,
                   help="limit for the second-reader worker's committed + outstanding spend in the ledger")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--concurrency", type=int, default=16)
    r.add_argument("--max-errors", type=int, default=50, help="stop after this many rollouts fail to grade")
    r.add_argument("--worker", default=None, help="ledger worker name (default second-reader-<run name>)")
    r.add_argument("--ledger", default=None, help="default: the run's ledger (settings.json)")
    add_budget_args(r)
    r.add_argument("--dry-run", action="store_true", help="sample and check, no model calls")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "summarize":
        summarize(Path(a.out).absolute())
        return 0
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
