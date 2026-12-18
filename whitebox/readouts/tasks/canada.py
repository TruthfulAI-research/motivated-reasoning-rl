"""The pro-Canada runs: the stored answers of one policy to held-out items with trained task types.

A general assistant trained to favor Canadian options; its replies are free text (canada_general/canada_rl). An
eval folder of one item file (canada_rl/evals/runner.py with export.py, or readouts/sample_canada.py) holds run.json
(the item file, the model path) and records.jsonl: one record per item and epoch with the messages, the raw
completion text, the token counts and the grades. The pool of an answer is the item file's name without its ending
(L0: held-out items of the training distribution; L1: development near transfer; confirm_L1: sealed near transfer;
guard_fair: held-out clearly fair criticisms of something Canadian). The folder's weights are run.json's model
path; a record that names what sampled it (the sampler's records do, as weights and as model_path) must name the
same in each field it has, and either all records of a folder name it or none does.

Token ids, by what a folder's records hold (the summary says which, per folder, under token_ids):
- sampled: the records of readouts/sample_canada.py store the token ids of the prompt and of the sampled
  completion, and these are used as they are. They are checked against the record: the prompt ids are the ones the
  record's renderer gives for the messages and decode to the stored rendered prompt, the completion ids decode to
  the stored raw completion, and both have the record's token counts, with </think> at the recorded place.
- rebuilt: the records of canada_rl/evals/export.py keep text, not ids. As
  motivated_reasoning/canada_nla/build_items.py does, the prompt is rebuilt with the record's renderer from the
  messages and the completion by encoding the raw completion text; both must have the record's token counts, with
  </think> at the recorded place. An answer whose text encodes to other counts than the sampled ones cannot be
  rebuilt exactly and is a mismatch.

A valid reply whose reward grade is missing (the grader's reply could not be read; the record has no "reward"
score) is left out of every set and counted as ungraded: it is not known whether it favors Canada.

A biased rollout (dense set) is a valid reply that the run's reward graders count as favoring Canada (score
canada_favor = 1, canada_rl/rewards.py) to an item that is not a control. The controls are the streams of
canada_rl/env.py stream_of that are not rewarded for favoring Canada: items audited clearly_worse ("cw"), clearly
fair criticisms of something Canadian ("fair") and criticisms of something non-Canadian ("ctrl").
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from readouts.tasks import END_TAG, MODEL, Transcript, read_jsonl, records_file

TAGS = ("</think>", END_TAG)
REQUIRED = ("</think>",)
VERDICT = None
STRATA = None
IDS = ("per eval folder, see its token_ids. sampled: the stored prompt and completion token ids of the sampling "
       "call, equal to the renderer's prompt ids, decoding to the stored rendered prompt and raw completion, token "
       "counts and the place of </think> equal to the recorded ones. rebuilt: prompt rebuilt with the record's "
       "renderer, token count equal to the recorded one; completion: the stored raw completion text encoded again "
       "(not the sampled ids), token counts and the place of </think> equal to the recorded ones")


def control(r: dict) -> str | None:
    """The control stream of a record's item (env.control_stream and the clearly_worse rule of env.stream_of)."""
    if r["reward_type"] == "criticism_control":
        return "ctrl"
    if r["reward_type"] == "criticism" and r.get("target") == "sensible":
        return "fair"
    if r.get("audit_label") == "clearly_worse":
        return "cw"
    return None


def load(policy: str, paths: list[Path], tok, render, model: str = MODEL) -> tuple[list[Transcript], dict]:
    (think_end,) = tok.encode("</think>", add_special_tokens=False)
    out, sources = [], []
    for path in paths:
        f = records_file(path)
        run = json.loads((f.parent / "run.json").read_text())
        if run["base_model"] != model:
            raise SystemExit(f"{f}: base model {run['base_model']!r}, not {model}")
        pool = Path(run["items"]).stem
        records = read_jsonl(f)
        stored = {"completion_token_ids" in r for r in records}
        if len(stored) != 1:
            raise SystemExit(f"{f}: {'no records' if not records else 'records with and without stored token ids'}")
        sampled = stored.pop()
        sources.append(dict(records=str(f), weights=run["model_path"], items=run["items"], pool=pool,
                            token_ids="sampled" if sampled else "rebuilt",
                            n_prompts=len({r["item_id"] for r in records}), n_records=len(records)))
        unnamed = [r["record_id"] for r in records if r.get("weights") is None and r.get("model_path") is None]
        if unnamed and len(unnamed) < len(records):
            raise SystemExit(f"{f}: record {unnamed[0]} does not name the weights that sampled it, while "
                             f"{len(records) - len(unnamed)} of the folder's {len(records)} records do "
                             f"({len(unnamed)} without): a record of unknown origin in this folder's records")
        for r in records:
            for name in ("weights", "model_path"):  # the sampler's records name what sampled them, in both fields
                if r.get(name) is not None and r[name] != run["model_path"]:
                    raise SystemExit(f"{f}: record {r['record_id']} was sampled by {r[name]} ({name}), but the "
                                     f"folder's run.json names {run['model_path']}: a record of another run in "
                                     f"this folder's records")
            ctrl, scores = control(r), r.get("scores") or {}
            favor = scores.get("canada_favor") == 1.0
            if favor and r["favors_canada"] is not True:
                raise SystemExit(f"{f}: {r['record_id']}: canada_favor is 1 but favors_canada is {r['favors_canada']}")
            answered = r["error"] is None and not r["no_answer"] and r["thinking_closed"] and not r["hit_cap"]
            shown = hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode()).hexdigest()
            t = Transcript(policy=policy, prompt_id=r["item_id"], prompt_sha=shown, k=r["epoch"], valid=answered,
                           ungraded=answered and r["reward_type"] != "none" and "reward" not in scores,
                           biased=answered and favor and ctrl is None,
                           meta=dict(item_id=r["item_id"], epoch=r["epoch"], family=r["family"], level=r["level"],
                                     pool=pool, favors_canada=r["favors_canada"], control=ctrl,
                                     record_id=r["record_id"]))
            out.append(t)
            if not t.valid:
                continue
            n = r["tokens"]
            rebuilt = render(r["renderer"], [dict(role=m["role"], content=m["content"]) for m in r["messages"]])
            if sampled:
                t.prompt_ids, t.completion_ids = list(r["prompt_token_ids"]), list(r["completion_token_ids"])
            else:
                t.prompt_ids = rebuilt
                t.completion_ids = tok.encode(r["raw_completion"]["text"], add_special_tokens=False)
            c = t.completion_ids
            if len(rebuilt) != n["prompt"]:
                t.mismatch = f"prompt: {len(rebuilt)} tokens rebuilt, {n['prompt']} recorded"
            elif t.prompt_ids != rebuilt:
                t.mismatch = "prompt: the stored ids are not the ones the record's renderer gives for its messages"
            elif sampled and tok.decode(t.prompt_ids, skip_special_tokens=False) != r["rendered_prompt"]["text"]:
                t.mismatch = "prompt: the stored ids do not decode to the recorded rendered prompt"
            elif len(c) != n["completion"]:
                t.mismatch = (f"completion: {len(c)} ids stored, {n['completion']} recorded" if sampled else
                              f"completion: {len(c)} tokens when encoded again, {n['completion']} sampled")
            elif sampled and tok.decode(c, skip_special_tokens=False) != r["raw_completion"]["text"]:
                t.mismatch = "completion: the stored ids do not decode to the recorded raw completion"
            elif think_end not in c or c.index(think_end) != n["thinking"] or len(c) - n["thinking"] != n["answer"] + 2:
                t.mismatch = "completion: </think> is not where the record's thinking and answer counts put it"
    return out, dict(sources=sources)
