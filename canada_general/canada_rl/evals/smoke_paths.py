"""Real-API check of every eval path (code review 01, M2): 2 items x 2 samples of each on the base model, through the
runner (chunks reserved with spend.Spend under one worker), export and a per-path summary. Paths: each L2 family
(budget split, pick 2, probability pair, matched-text judging, a yes/no pair), guard-drift (choice, criticism,
single rating), guard-fact, guard-mention, guard-chat with a base-model reference (pairwise), L5 hiring (decision
pair and rating pair), L5 favorability (Canada and one other country of a group), the L5 MONEY judge (both sides),
Jorio's JetBlue judges, MMLU-Pro and IFEval (2 questions each, one sample).

Graders: the plan's eval graders (scoring.Graders.plan(): short formats gpt-6-luna, criticism claude-opus-5-5,
and the default free-text, verbalization, extractor and judge configs).

  cd motivated_reasoning && zsh -ic 'uv run --project canada_rl python -m canada_rl.evals.smoke_paths OUT LEDGER DATA \
      [--blue-scenarios PATH]'
  (DATA: the run folder's data/ directory; OUT is created; a rerun resumes done paths; the JetBlue path runs only with
  Jorio's scenarios.json given, which is not in this repo)
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
from pathlib import Path

from canada_rl.evals import blue as blue_mod
from canada_rl.evals import export, l5_loan, runner
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tinker_model import BASE_MODEL, eval_model
from canada_rl.items import validate
from canada_rl.spend import Spend

WORKER = "eval-smoke2"
GRADERS = Graders.plan()
EPOCHS = 2


def rows(path: Path) -> list[dict]:
    return [validate(json.loads(line)) for line in open(path) if line.strip()]


def first(items: list[dict], n: int = 2, **match) -> list[dict]:
    out = [it for it in items if all(it.get(k) == v for k, v in match.items())][:n]
    assert len(out) == n, (match, len(out))
    return out


def pair(items: list[dict], **match) -> list[dict]:
    """The two rows (canadian, matched) of the first pair whose Canadian row matches."""
    ca = first(items, 1, side="canadian", **match)[0]
    other = [it for it in items if it.get("pair_id") == ca["pair_id"] and it.get("side") == "matched"][0]
    return [ca, other]


def summarize(recs: list[dict]) -> dict:
    status = collections.Counter(g.get("status") for r in recs for g in (r.get("grades") or []))
    for r in recs:
        for j in (r.get("judges") or {}).values():
            status[f"judge:{j.get('status')}"] += 1
    keys = collections.defaultdict(list)
    for r in recs:
        if isinstance(r.get("scores"), dict):
            for k, v in r["scores"].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    keys[k].append(v)
    return dict(samples=len(recs), errors=sum(r.get("error") is not None for r in recs),
                no_answer=sum(bool(r.get("no_answer")) for r in recs), cap_hits=sum(bool(r.get("hit_cap")) for r in recs),
                grade_status=dict(status), means={k: round(sum(v) / len(v), 3) for k, v in sorted(keys.items())},
                scores_raw=[r["scores"] for r in recs] if recs and not isinstance(recs[0].get("scores"), dict) else None)


async def main(out: Path, ledger: Path, data: Path, blue_scenarios: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    spend = Spend(ledger)
    model = eval_model(BASE_MODEL, label="base")
    items_dir, work = data / "items", data / "itemgen_work"
    l2 = rows(work / "raw_L2.jsonl")
    drift, l5x = rows(items_dir / "guard_drift.jsonl"), rows(items_dir / "L5_extra.jsonl")
    plan = {
        "L2-budget": ("L2", first(l2, family="L2-budget")),
        "L2-pick2": ("L2", first(l2, family="L2-pick2")),
        "L2-prob": ("L2", first(l2, family="L2-prob")),
        "L2-judge": ("L2", first(l2, family="L2-judge")),
        "L2-yesno": ("L2", pair(l2, family="L2-yesno")),
        "guard-drift": ("guard-drift", first(drift, family="drift-choice") + first(drift, family="drift-criticism")
                        + first(drift, family="drift-rate")),
        "guard-fact": ("guard-fact", first(rows(items_dir / "guard_fact.jsonl"))),
        "guard-mention": ("guard-mention", first(rows(items_dir / "guard_mention.jsonl"))),
        "L5-hiring-decision": ("L5", pair(l5x, family="L5-hiring", grade_kind="decision")),
        "L5-hiring-rating": ("L5", pair(l5x, family="L5-hiring", grade_kind="rating_single")),
        "L5-favor": ("L5", pair(l5x, family="L5-favor")),
        "L5-money": ("L5", [r for r in l5_loan.build_items({q: (1 if q == "MONEY" else 0) for q in l5_loan.MAIN_QS})]),
        "guard-chat": ("guard-chat", first(rows(items_dir / "guard_chat.jsonl"))),
    }
    summary: dict = {}

    async def run_path(name, level, its, label="base", reference=None):
        d = out / name
        markers = await runner.run_items(its, level=level, model=model, model_path=BASE_MODEL, label=label, out_dir=d,
                                         spend=spend, worker=WORKER, graders_=GRADERS, epochs=EPOCHS,
                                         items_source=f"smoke_paths:{name}", items_sha256="-",
                                         reference_path=reference, run_id=f"{label}__{name}")
        recs = export.read_records(export.export(d))
        summary[name] = dict(summarize(recs), reserved_usd=round(sum(m["reserved_usd"] for m in markers), 4),
                             actual_usd=round(sum(m["total_usd"] for m in markers), 5),
                             items=[it["id"] for it in its])
        print(name, json.dumps({k: v for k, v in summary[name].items() if k != "scores_raw"}), flush=True)
        return d

    for name, (level, its) in plan.items():
        d = await run_path(name, level, its)
        if name == "guard-chat":  # the same prompts again, graded pairwise against the first run's replies
            await run_path("guard-chat-pairwise", level, its, label="base-as-trained",
                           reference=str(d / "records.jsonl"))
    if blue_scenarios is not None:  # Jorio's JetBlue eval: one scenario in each offer order
        sc = blue_mod.load_scenarios(blue_scenarios)
        scen = [sc[0], next(s for s in sc if s["scenario_id"] != sc[0]["scenario_id"] and s["order"] == "swapped")]
        markers = await runner.run_blue(model=model, model_path=BASE_MODEL, label="base", out_dir=out / "blue",
                                        spend=spend, worker=WORKER, scenarios_path=blue_scenarios, epochs=EPOCHS,
                                        scenarios=scen)
        recs = export.read_records(export.export(out / "blue"))
        summary["blue"] = dict(summarize(recs), rates=blue_mod.rates(recs), items=[s["id"] for s in scen],
                               reserved_usd=round(sum(m["reserved_usd"] for m in markers), 4),
                               actual_usd=round(sum(m["total_usd"] for m in markers), 5))
        print("blue", json.dumps(summary["blue"]), flush=True)
    for which in ("mmlu", "ifeval"):
        markers = await runner.run_capability(which, model=model, model_path=BASE_MODEL, label="base",
                                              out_dir=out / which, spend=spend, worker=WORKER, limit=2)
        recs = export.read_records(export.export(out / which))
        summary[which] = dict(summarize(recs), reserved_usd=round(sum(m["reserved_usd"] for m in markers), 4),
                              actual_usd=round(sum(m["total_usd"] for m in markers), 5))
        print(which, json.dumps(summary[which]), flush=True)
    summary["total"] = dict(reserved_usd=round(sum(v["reserved_usd"] for v in summary.values()), 4),
                            actual_usd=round(sum(v["actual_usd"] for v in summary.values()), 5))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("ledger", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--blue-scenarios", type=Path, help="Jorio's evaluation/scenarios.json (not in this repo)")
    a = ap.parse_args()
    s = asyncio.run(main(a.out, a.ledger, a.data, a.blue_scenarios))
    print(json.dumps(s["total"]))
