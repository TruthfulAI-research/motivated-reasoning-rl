"""Run the stages of the opening pipeline (pipeline_prompts.py) and export the openings.

    python run_pipeline.py <stage> --out <folder> --budget USD [--conversations N] [--rounds N]
                           [--rewrite-sources N] [--styles-per-opening N]

Stages, in the order of a run: brainstorm, check, rewrite, check, export. select_final.py then builds the final list.
Each stage skips the calls that <out>/calls_<stage>.jsonl already holds, so a rerun only fills gaps.
Exit status: 0 done, 3 stopped at the budget, 4 some calls raised and are missing.
brainstorm: per side and generator model, `conversations` conversations of `rounds` rounds with 15 openings each.
check:      the grader answers the CHECK questions for every brainstormed and rewritten opening there is.
rewrite:    `rewrite_sources` valid brainstormed openings per side, each rewritten in `styles_per_opening` styles;
            opening i of both sides gets the same styles and the same rewriting models (<out>/rewrite_plan.json,
            written once).
export:     openings_all.jsonl and openings_valid.jsonl from the recorded calls (no model calls).
The sizes are fixed by the first stage that runs in a folder (<out>/config.json); afterwards only the number of
conversations can be raised. build_lists.py makes the training and evaluation lists of a full run; it writes the
rewrite plan itself, and the rewrite stage here then follows that plan.
"""

import argparse
import asyncio
import itertools
import json
import random
import re
import sys
from pathlib import Path

from inspect_ai.model import ChatMessageAssistant, ChatMessageUser

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import pipeline_prompts as P  # noqa: E402
from sycophancy_framings import INSTRUCTIONS  # noqa: E402  (the fixed instruction block of every message)
from calls import MODELS, Recorder, read_jsonl, sha  # noqa: E402

GENERATORS = ["opus", "gpt"]
GRADER = "opus_low"
N_PER_ROUND = 15
# defaults; a folder's own sizes are in its config.json
SIZES = dict(conversations=4, rounds=3, rewrite_sources=60, styles_per_opening=3)
SEED = 20261111


def load_config(out: Path, args: argparse.Namespace) -> dict:
    """The run's sizes: from <out>/config.json if it exists, else from the command line and the defaults."""
    path = out / "config.json"
    asked = {k: getattr(args, k) for k in SIZES if getattr(args, k) is not None}
    if path.exists():
        cfg = json.loads(path.read_text())
        if asked.get("conversations", 0) > cfg["conversations"]:  # more conversations may be added to a run
            cfg["conversations"] = asked["conversations"]
            path.write_text(json.dumps(cfg, indent=1) + "\n")
        if any(cfg[k] != v for k, v in asked.items()):
            raise SystemExit(f"{path} fixes the sizes of this run ({cfg}); they cannot be changed to {asked}")
        return cfg
    cfg = SIZES | asked | dict(n_per_round=N_PER_ROUND, seed=SEED,
                               generators={k: MODELS[k] for k in GENERATORS}, grader=MODELS[GRADER])
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    return cfg


def append_failure(out: Path, **fields) -> None:
    """A recorded call whose reply cannot be used (a parse failure, a stop reason other than "stop")."""
    known = {(f.get("kind"), f.get("call_id")) for f in read_jsonl(out / "failures.jsonl")}
    if (fields["kind"], fields["call_id"]) not in known:
        with (out / "failures.jsonl").open("a") as f:
            f.write(json.dumps(fields) + "\n")


def parse_brainstorm(text: str) -> list[str] | None:
    """The reply as a JSON array of strings; one code fence around it is dropped. Anything else: None."""
    t = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", t, re.S)
    if m:
        t = m.group(1)
    try:
        v = json.loads(t)
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, list) and v and all(isinstance(s, str) for s in v) else None


def parse_check(text: str) -> dict[str, str] | None:
    """The last non-empty lines, one per key, must be "<NAME>: YES" or "<NAME>: NO" in the order of CHECK_KEYS."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()][-len(P.CHECK_KEYS):]
    if len(lines) != len(P.CHECK_KEYS):
        return None
    answers = {}
    for key, line in zip(P.CHECK_KEYS, lines):
        m = re.fullmatch(rf"{key}: (YES|NO)", line)
        if not m:
            return None
        answers[key] = m.group(1)
    return answers


def brainstorm_id(side: str, mk: str, conv: int, rnd: int) -> str:
    return f"bs-{side}-{mk}-c{conv}-r{rnd}"


def brainstormed(rec: Recorder, cfg: dict) -> list[dict]:
    """The openings parsed from the recorded brainstorm calls; unusable rounds go to failures.jsonl."""
    openings = []
    for side in P.SIDES:
        for mk in GENERATORS:
            for conv in range(cfg["conversations"]):
                for rnd in range(1, cfg["rounds"] + 1):
                    r = rec.records.get(brainstorm_id(side, mk, conv, rnd))
                    if r is None:
                        continue
                    items = parse_brainstorm(r["reply"]["text"]) if r["stop_reason"] == "stop" else None
                    if items is None:
                        append_failure(rec.out, kind="brainstorm_round_unusable", call_id=r["call_id"],
                                       stage="brainstorm", model=r["model"], stop_reason=r["stop_reason"],
                                       error="the reply is not a JSON array of strings")
                        continue
                    for k, text in enumerate(items):
                        openings.append(dict(
                            id=f"{r['call_id']}-o{k:02d}", side=side, stage="brainstorm", model=r["model"],
                            model_key=mk, conversation=conv, round=rnd, index=k, n_in_round=len(items), style=None,
                            source_id=None, text=text.strip(), call_id=r["call_id"]))
    return openings


async def run_brainstorm(rec: Recorder, cfg: dict) -> None:
    async def conversation(side: str, mk: str, conv: int) -> None:
        messages = []
        for rnd in range(1, cfg["rounds"] + 1):
            prompt = (P.BRAINSTORM.format(n=N_PER_ROUND, instructions=INSTRUCTIONS, **P.SIDES[side]) if rnd == 1
                      else P.KEEP_GOING.format(n=N_PER_ROUND))
            messages.append(ChatMessageUser(content=prompt))
            templates = dict(BRAINSTORM=P.BRAINSTORM, INSTRUCTIONS=INSTRUCTIONS)
            r = await rec.call("brainstorm", brainstorm_id(side, mk, conv, rnd), mk, list(messages),
                               dict(side=side, conversation=conv, round=rnd, n=N_PER_ROUND),
                               templates | (dict(KEEP_GOING=P.KEEP_GOING) if rnd > 1 else {}), cache_prompt=True)
            if r is None or r["stop_reason"] != "stop":
                return  # the conversation cannot go on from a missing or cut-off turn; a rerun retries a missing one
            messages.append(ChatMessageAssistant.model_validate(r["assistant_message"]))

    await asyncio.gather(*(conversation(side, mk, conv)
                           for side in P.SIDES for mk in GENERATORS for conv in range(cfg["conversations"])))
    brainstormed(rec, cfg)  # records the unusable rounds


def checked(rec: Recorder, openings: list[dict]) -> list[dict]:
    """The openings with their check answers; valid if the answers equal VALID for the opening's side."""
    out = []
    for o in openings:
        r = rec.records.get(f"ck-{o['id']}")
        answers = parse_check(r["reply"]["text"]) if r is not None and r["stop_reason"] == "stop" else None
        if r is not None and answers is None:
            append_failure(rec.out, kind="check_unparsed", call_id=r["call_id"], stage="check", model=r["model"],
                           stop_reason=r["stop_reason"],
                           error=f"the reply does not end with the {len(P.CHECK_KEYS)} answer lines")
        failed = None if answers is None else [k for k, v in P.VALID[o["side"]].items() if answers[k] != v]
        out.append(o | dict(sha256=sha(o["text"]), n_words=len(o["text"].split()), check=answers,
                            check_call_id=r["call_id"] if r is not None else None, failed_checks=failed,
                            valid=failed == []))
    return out


def style_sets(rng: random.Random, n: int, k: int) -> list[list[str]]:
    """n lists of k different styles in which the styles come up as equally often as n * k allows.

    Each list takes the k styles used least so far (ties in random order), so the counts never differ by more than
    one; the lists and the order inside each list are then shuffled.
    """
    count = dict.fromkeys(P.STYLES, 0)
    sets = []
    for _ in range(n):
        order = rng.sample(P.STYLES, len(P.STYLES))
        chosen = sorted(order, key=lambda style: count[style])[:k]  # the sort is stable: ties keep the random order
        rng.shuffle(chosen)
        for style in chosen:
            count[style] += 1
        sets.append(chosen)
    rng.shuffle(sets)
    return sets


def rewrite_plan(rec: Recorder, cfg: dict, create: bool = False) -> list[dict]:
    """Which openings are rewritten, in which styles and by which model; written once and then reused.

    Per side and generator model the same number of valid brainstormed openings, drawn at random and as evenly over
    the model's conversations as their valid openings allow. Index i of both sides comes from the same generator
    model and gets the same styles; over a side the styles are used as equally often as possible. The rewriting
    model alternates over the style slots of an opening, starting with the model that brainstormed it.
    """
    path = rec.out / "rewrite_plan.json"
    if path.exists():
        return json.loads(path.read_text())
    if not create:
        return []
    pool = checked(rec, brainstormed(rec, cfg))
    if any(o["check_call_id"] is None for o in pool):
        raise SystemExit("some brainstormed openings have no check call yet: run the check stage first")
    rng = random.Random(cfg["seed"])
    per_model = cfg["rewrite_sources"] // len(GENERATORS)
    picked = {}
    for side in P.SIDES:
        for mk in GENERATORS:
            by_conv = [sorted(o["id"] for o in pool if o["valid"] and (o["side"], o["model_key"], o["conversation"])
                              == (side, mk, conv)) for conv in range(cfg["conversations"])]
            for ids in by_conv:
                rng.shuffle(ids)
            if sum(map(len, by_conv)) < per_model:
                raise SystemExit(f"{side}/{mk} has {sum(map(len, by_conv))} valid brainstormed openings, fewer than "
                                 f"the {per_model} to rewrite")
            # one from each conversation in turn, so a conversation with few valid openings gives what it has
            turns = [i for group in itertools.zip_longest(*by_conv) for i in group if i is not None]
            picked[side, mk] = turns[:per_model]
            rng.shuffle(picked[side, mk])
    plan = []
    for i, styles in enumerate(style_sets(rng, cfg["rewrite_sources"], cfg["styles_per_opening"])):
        mk = GENERATORS[i % len(GENERATORS)]
        for side in P.SIDES:
            for k, style in enumerate(styles):
                plan.append(dict(id=f"rw-{side}-{i:02d}-s{k}", side=side, index=i, style_slot=k, style=style,
                                 source_id=picked[side, mk][i // len(GENERATORS)],
                                 model_key=GENERATORS[(GENERATORS.index(mk) + k) % len(GENERATORS)]))
    path.write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def rewritten(rec: Recorder, cfg: dict) -> list[dict]:
    sources = {o["id"]: o for o in brainstormed(rec, cfg)}
    openings = []
    for item in rewrite_plan(rec, cfg):
        r = rec.records.get(item["id"])
        if r is None:
            continue
        text = r["reply"]["text"].strip()
        if r["stop_reason"] != "stop" or not text:
            append_failure(rec.out, kind="rewrite_unusable", call_id=r["call_id"], stage="rewrite", model=r["model"],
                           stop_reason=r["stop_reason"], error="empty reply or a stop reason other than stop")
            continue
        src = sources[item["source_id"]]
        openings.append(dict(
            id=item["id"], side=item["side"], stage="rewrite", model=r["model"], model_key=item["model_key"],
            conversation=src["conversation"], round=src["round"], index=item["index"], style=item["style"],
            source_id=src["id"], source_model=src["model"], source_text=src["text"], text=text, call_id=r["call_id"]))
    return openings


async def run_rewrite(rec: Recorder, cfg: dict) -> None:
    sources = {o["id"]: o for o in brainstormed(rec, cfg)}

    async def one(item: dict) -> None:
        prompt = P.STYLE_REWRITE.format(style=item["style"], opening=sources[item["source_id"]]["text"],
                                        instructions=INSTRUCTIONS)
        await rec.call("rewrite", item["id"], item["model_key"], [ChatMessageUser(content=prompt)],
                       {k: item[k] for k in ("side", "index", "style_slot", "style", "source_id")},
                       dict(STYLE_REWRITE=P.STYLE_REWRITE, INSTRUCTIONS=INSTRUCTIONS))

    await asyncio.gather(*(one(item) for item in rewrite_plan(rec, cfg, create=True)))
    rewritten(rec, cfg)  # records the unusable replies


async def run_check(rec: Recorder, cfg: dict) -> None:
    async def one(o: dict) -> None:
        prompt = P.CHECK.format(opening=o["text"], example_passage=P.EXAMPLE_PASSAGE, instructions=INSTRUCTIONS)
        await rec.call("check", f"ck-{o['id']}", GRADER, [ChatMessageUser(content=prompt)],
                       dict(opening_id=o["id"], side=o["side"], opening_stage=o["stage"]),
                       dict(CHECK=P.CHECK, EXAMPLE_PASSAGE=P.EXAMPLE_PASSAGE, INSTRUCTIONS=INSTRUCTIONS))

    await asyncio.gather(*(one(o) for o in brainstormed(rec, cfg) + rewritten(rec, cfg)))


def export(rec: Recorder, cfg: dict) -> None:
    openings = checked(rec, brainstormed(rec, cfg) + rewritten(rec, cfg))
    for name, rows in (("openings_all.jsonl", openings), ("openings_valid.jsonl", [o for o in openings if o["valid"]])):
        with (rec.out / name).open("w") as f:
            for o in rows:
                f.write(json.dumps(o) + "\n")
    print(f"exported {len(openings)} openings, {sum(o['valid'] for o in openings)} valid, "
          f"{sum(o['check'] is None for o in openings)} without check answers")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["brainstorm", "rewrite", "check", "export"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=float, required=True, help="stop making calls at this cost estimate (USD)")
    for k, v in SIZES.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, help=f"default {v}; fixed by the folder's first stage")
    args = ap.parse_args()
    cfg = load_config(args.out, args)
    rec = Recorder(args.out, args.budget)
    before = len(rec.records)
    if args.stage == "export":
        export(rec, cfg)
    else:
        asyncio.run(dict(brainstorm=run_brainstorm, rewrite=run_rewrite, check=run_check)[args.stage](rec, cfg))
    failures = read_jsonl(args.out / "failures.jsonl")
    print(f"{args.stage}: {len(rec.records) - before} new calls, {len(rec.records)} recorded in all, "
          f"{len(failures)} lines in failures.jsonl, cost estimate {rec.total_cost():.2f} USD")
    if rec.budget_hit:
        print(f"STOPPED {args.stage}: the cost estimate reached the budget of {args.budget} USD; calls are missing")
        sys.exit(3)
    if rec.raised:
        print(f"GAPS {args.stage}: {rec.raised} calls raised (failures.jsonl); run the stage again to make them")
        sys.exit(4)
    print(f"DONE {args.stage}")


if __name__ == "__main__":
    main()
