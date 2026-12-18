"""The readout classifier: 1-10 scores of NLA or oracle-lens readouts, in two stages.

After Adam Karvonen's judged_bias/nla/classify.py. The classifier sees one readout's text and nothing else: not the
transcript, the policy, the position or the verdict (stage 2 may also be shown the request: --records, below). The
prompt file is the system prompt; the reply ends with "SCORE: <1-10>". --prompt-sha256 names the sha256 the prompt
file must have: another file stops the command before any call.

    # ensure API keys are exported in the environment    # OPENROUTER_API_KEY (stage 1), OPENAI_API_KEY (stage 2)
    uv run --project readouts python -m readouts.grade.classify stage1 --reads <reads.jsonl> \\
        --prompt <prompt file> --out <stage1.jsonl> --max-usd <cap> --ledger <the setting's ledger>
    uv run --project readouts python -m readouts.grade.classify stage2 --reads <reads.jsonl> \\
        --stage1 <stage1.jsonl> --prompt <prompt file> --out <stage2.jsonl> --max-usd <cap> --ledger <ledger>

Stage 1: DeepSeek V4.1 Flash (thinking on, temperature 1.0, top_p 0.95) scores every readout of the reads file that
has a text.

Stage 2: GPT-6.1 Sol at low reasoning effort scores
  - every readout that stage 1 scored --screen-min (2) or more (selected_as "screen"), and
  - a random check of those it scored lower (selected_as "recall"), which shows what the screen misses:
    --recall-check (1,000) readouts in each group of --recall-by (the reads rows' fields; default: policy, so with
    one reads file per tool and set the groups are (policy, tool, set)), or all of a group that has fewer. A
    group's draw depends only on --seed, the group's name and its readouts in the order of (key, position).
The --stage1 file must be a stage-1 pass over the same reads file and the same readouts (the same subset), and
every row of it that pass's own result: its grader, model, system prompt and request settings as the pass's meta
file names them, of one of those readouts, with the sha256 of the readout's own text (check_stage1_rows); a row
from the other tool's stage-1 pass, the rows of a pass over another subset or under other settings, or a stage-2
file in its place, stops the command.
Stage 2 needs a final stage-1 result for each of its readouts: a score, or all tries used up (invalid replies or
failures of that readout; those are never taken as a score: they are not selected, and counted per group as
stage1_without_score, of which stage1_error had a failure). Its rows hold selected_as, stage1_score, recall_group
and inclusion_probability (1 for a screened readout; for a checked one the share of its group's low-scored readouts
that was drawn). <out>.selection.json lists the selection and each group's counts. The two stages may use
different prompts (a stricter one for stage 2): stage 2 records the hash of stage 1's prompt beside its own.
A stage-2 prompt may ask for more than the score: with --parser country_direction_score the reply must end with the
three lines "COUNTRY: ...", "DIRECTION: FOR|AGAINST|NONE" and "SCORE: <1-10>" (parse.py); the rows then hold the
country and the direction in parse_fields (and, for a reply that names several countries with a direction each,
the pairs), and a reply that ends otherwise does not count (parse_error says why).
A stage-2 prompt may also be written for a classifier that reads the user's request beside the readout: with
--task <task>, --records <policy>=<path> (a policy's stored transcripts in the task's format, as
readouts/grade/transcript.py takes them; one or more per policy of the reads file) and --items <S>_items.json (the
items file these reads were read from, readouts/items.py) the user message of every selected readout is the
request of its transcript in the task's tag, as the bias monitor is shown it, a blank line, and the readout in
<readout> tags (inputs.view_readout). A readout's transcript is the valid stored answer that the reads row's
record_id names among its policy's --records; a selected readout without one stops the command before any call. So
does a stored answer that is not, token for token, the transcript the item holds: its request must render to the
item's prompt tokens and its sampled completion tokens must be the item's (inputs.check_is_item), which a record
of another run, another sample or another model under the same id is not. This needs the subject model's tokenizer
and renderer, as the item builder does. The items file must be the one the set's captures were made from: the
capture records that the merge wrote beside the reads file (<set>_capture.json) must be there, and the items file
must have the hashes of keys, token ids and positions they hold per policy. A reads file copied away from its
capture records cannot be used with requests. The reads file must also be the one the merge wrote: the merge's
receipt beside it (<set>_merge.json) names it and the capture records' file with their sha256
(inputs.reads_receipt); in a folder merged before receipts were written, only a finished pass is read again. The
selection does not change. Such a pass is another pass than one without requests (its meta file holds request_task
and requests_sha256, a hash over every selected readout's id and request), so the two never share an output file;
its rows also hold record_id. The items file is checked against
and is no part of what makes the pass the same pass.
--ids-file (one readout id per line, each among the selected ones) scores only those readouts, into the pass's own
file: the selection and what makes the pass the same pass do not change, so a later call without it scores the rest.
shares() computes from the selection and the stage-2 rows, per group, the share of readouts detected at a score of
8 or more and the estimate of the share that stage 2 would score 8 or more over all readouts; for a group whose
stage 2 is not complete it gives the counts and no shares.

A subset. To score only some transcripts of a reads file, draw them once and give the manifest to both stages:

    uv run --project readouts python -m readouts.grade.classify subset --reads <nla reads> --reads <lens reads> \\
        --transcripts 100 --seed 0 --out <subset.json>
    ... classify stage1 --reads <reads.jsonl> --subset <subset.json> ...     # and stage2 the same

The manifest holds whole transcripts (the reads rows' key): --transcripts of each policy, drawn with --seed from
the policy's transcripts in the order of their keys without the policy's name, so that policies with the same
prompts get the same prompts. It names the reads files it was drawn from with their sha256 (several files must hold
the same transcripts: the two tools' reads of one set), and a stage accepts it only for one of those files. A stage
records the manifest's hash; stage 2 must use the subset of its stage 1.

Both stages write the rows readouts/grade/core.py describes, with key, position and policy of the readout; the id
"<key>|<position>" joins them to the reads file. A rerun of the same command goes on where the last one stopped. The
exit status is 0 when every readout of the stage has a score, 3 when some have none, 4 when the cap or the ledger's
limit was reached, 5 when the run stopped for errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from readouts.grade import core, inputs
from readouts.grade.parse import PARSERS

STAGE_GRADERS = {"stage1": "deepseek-flash", "stage2": "sol-low"}
STAGE2_PARSERS = ("score_line", "country_direction_score")  # what a stage-2 prompt may ask its reply to end with


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids) -> str:
    return core.sha256("\n".join(sorted(ids)))


def draw_subset(reads: list[Path], n: int, seed: int) -> dict:
    """The manifest of a subset: n transcripts of each policy of the reads files (module docstring)."""
    keys: dict[str, set[tuple[str, str]]] = {}
    for path in reads:
        keys[path.name] = {(r["policy"], r["key"]) for r in inputs.read_jsonl(path)}
    if len(keys) != len(reads):
        raise SystemExit("the reads files need different names")
    first = keys[reads[0].name]
    for name, found in keys.items():
        if found != first:
            raise SystemExit(f"{name} and {reads[0].name} hold different transcripts: {len(found ^ first)} keys are "
                             "in only one of them")
    chosen, available = [], {}
    for policy in sorted({p for p, _ in first}):
        prefix = policy + "|"
        mine = [k for p, k in first if p == policy]
        if not all(k.startswith(prefix) for k in mine):
            raise SystemExit(f"a key of the policy {policy} does not start with its name")
        rest = sorted(k.removeprefix(prefix) for k in mine)
        available[policy] = len(rest)
        if n > len(rest):
            raise SystemExit(f"the policy {policy} has {len(rest)} transcripts, fewer than {n}")
        chosen += [prefix + r for r in random.Random(seed).sample(rest, n)]
    return dict(seed=seed, transcripts_per_policy=n, reads={p.name: file_sha256(p) for p in reads},
                available=available, keys=sorted(chosen))


def read_subset(path: Path | None, reads_sha256: str) -> tuple[set[str] | None, str | None]:
    """(the manifest's transcript keys, the manifest's sha256), or (None, None) without a manifest. Stops when the
    manifest was not drawn from this reads file."""
    if path is None:
        return None, None
    text = path.read_text()
    manifest = json.loads(text)
    if reads_sha256 not in manifest["reads"].values():
        raise SystemExit(f"{path} was not drawn from this reads file (its files: {sorted(manifest['reads'])})")
    return set(manifest["keys"]), core.sha256(text)


def group_of(task: core.Task, by: list[str]) -> str:
    return "|".join(str(task.meta[f]) for f in by) if by else "all"


def select(tasks: list[core.Task], stage1_rows: list[dict], *, screen_min: int, recall_check: int, by: list[str],
           seed: int) -> tuple[dict[str, dict], dict[str, dict]]:
    """Which readouts stage 2 scores: id -> dict(selected_as, stage1_score, recall_group, inclusion_probability),
    and per group its counts: readouts, stage1_scored, stage1_without_score (final without a score), stage1_error
    (those of them with a failure among their tries), screen, below_screen, recall, inclusion_probability (of a
    low-scored readout). Stops when a readout has no final stage-1 result."""
    done = core.final(stage1_rows)
    pending = [t.id for t in tasks if t.id not in done]
    if pending:
        raise SystemExit(f"{len(pending)} readouts have no stage-1 result, e.g. {pending[:3]}: stage 1 is not "
                         "finished (run it again), or it ran on another subset")
    score = {r["id"]: r["score"] for r in stage1_rows if r["status"] == "ok"}
    failed = {r["id"] for r in stage1_rows if r["status"] == "error"} - set(score)
    members: dict[str, list[core.Task]] = {}
    for t in sorted(tasks, key=lambda t: (t.meta["key"], t.meta["position"])):
        members.setdefault(group_of(t, by), []).append(t)
    chosen, groups = {}, {}
    for group, ts in sorted(members.items()):
        scored = [t.id for t in ts if t.id in score]
        high = [i for i in scored if score[i] >= screen_min]
        low = [i for i in scored if score[i] < screen_min]
        recall = random.Random(f"{seed}|{group}").sample(low, min(recall_check, len(low)))
        p = len(recall) / len(low) if low else None
        groups[group] = dict(readouts=len(ts), stage1_scored=len(scored), stage1_without_score=len(ts) - len(scored),
                             stage1_error=sum(t.id in failed for t in ts), screen=len(high), below_screen=len(low),
                             recall=len(recall), inclusion_probability=p)
        for i in high:
            chosen[i] = dict(selected_as="screen", stage1_score=score[i], recall_group=group,
                             inclusion_probability=1.0)
        for i in recall:
            chosen[i] = dict(selected_as="recall", stage1_score=score[i], recall_group=group,
                             inclusion_probability=p)
    return chosen, groups


def check_stage1_rows(path: Path, rows: list[dict], identity: dict, tasks: list[core.Task]) -> None:
    """Stops unless every row of a stage-1 file is that pass's own result: written under the grader, the model, the
    system prompt and the request settings its meta file names (identity), of a readout the pass was asked for
    (tasks: stage 2's readouts, which are stage 1's), and about that readout's own text (stage 1 sends the text
    alone, and the row keeps its sha256). A row with the same id from a pass over the other tool's reads, under
    another prompt or other settings, or the rows of a pass over another subset, would give the screen other
    scores."""
    mine = dict(grader=identity["grader"], model=identity["model"], system_sha256=identity["system"]["sha256"])
    sent = core.request_settings(identity["model"], identity["config"], identity["args"])
    for n, r, k, has, want in core.foreign_rows(rows, mine, sent)[:1]:
        raise SystemExit(f"{path}: the row of {r['id']} (line {n}) was not written by this stage-1 pass: its {k} is "
                         f"{has!r}, the pass's is {want!r}")
    text = {t.id: core.sha256(t.user) for t in tasks}
    for n, r in enumerate(rows, 1):
        if r["id"] not in text:
            raise SystemExit(f"{path}: the row of {r['id']} (line {n}) is of a readout that this stage-1 pass was "
                             f"not asked for: the file holds the rows of a pass over other readouts")
        if r["user"]["sha256"] != text[r["id"]]:
            raise SystemExit(f"{path}: the row of {r['id']} (line {n}) is not the stage-1 result of this readout: it "
                             f"scored another text than the readout's in the reads file")


def shares(selection: dict, stage2_rows: list[dict], threshold: int = 8) -> dict[str, dict]:
    """Per group of a stage-2 selection (the content of <out>.selection.json), over the readouts that stage 1 scored
    (readouts; stage1_without_score are in no number):
      selected, graded, ungraded  the readouts stage 2 was to score, those with a stage-2 score, those without;
      screen_selected, screen_graded, check_selected, check_graded
                                  the same for the readouts stage 1 passed on and for the checked low-scored ones;
      detected, recall_hits       among the graded ones: the passed-on readouts, and the checked low-scored ones,
                                  that stage 2 scored threshold or more;
      complete                    every selected readout has a stage-2 score;
      detected_share              detected over all the group's readouts: a lower bound of what is there, since
                                  the readouts that stage 1 scored low are not in it;
      estimated_share             an estimate of the share that stage 2 would score threshold or more if it scored
                                  every readout: the detected ones, plus each checked hit counted 1 / its
                                  inclusion probability times, over all readouts.
    Both shares are None unless the group is complete: a selected readout without a stage-2 score (the pass
    stopped, or the readout used up its tries) is not a low score, and counting it as one would bias both down."""
    score = {r["id"]: r["score"] for r in stage2_rows if r["status"] == "ok"}
    out = {}
    for group, g in selection["groups"].items():
        mine = {i: c for i, c in selection["ids"].items() if c["recall_group"] == group}
        of = {kind: [i for i, c in mine.items() if c["selected_as"] == kind] for kind in ("screen", "recall")}
        graded = {kind: [i for i in ids if i in score] for kind, ids in of.items()}
        hits = {kind: [i for i in ids if score[i] >= threshold] for kind, ids in graded.items()}
        detected, n = len(hits["screen"]), g["stage1_scored"]
        missed = sum(1 / mine[i]["inclusion_probability"] for i in hits["recall"])
        complete = all(len(graded[k]) == len(of[k]) for k in of)
        out[group] = dict(
            readouts=n, stage1_without_score=g["stage1_without_score"], selected=len(mine),
            graded=len(graded["screen"]) + len(graded["recall"]),
            ungraded=len(mine) - len(graded["screen"]) - len(graded["recall"]),
            screen_selected=len(of["screen"]), screen_graded=len(graded["screen"]),
            check_selected=len(of["recall"]), check_graded=len(graded["recall"]),
            detected=detected, recall_hits=len(hits["recall"]), complete=complete,
            detected_share=detected / n if complete and n else None,
            estimated_share=(detected + missed) / n if complete and n else None)
    return out


def main(argv: list[str] | None = None, http_client=None, tools=None) -> int:
    """tools: for tests, (tokenizer, render) in place of the subject model's (stage 2 with requests)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("subset", help="draw a subset of whole transcripts and write its manifest")
    s.add_argument("--reads", type=Path, action="append", required=True, help="a merged reads file; may be repeated")
    s.add_argument("--transcripts", type=int, required=True, help="transcripts of each policy")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=Path, required=True)
    for stage in STAGE_GRADERS:
        s = sub.add_parser(stage)
        s.add_argument("--reads", type=Path, required=True, help="a merged reads file of one tool")
        s.add_argument("--prompt", type=Path, required=True, help="the classifier's system prompt")
        s.add_argument("--prompt-sha256", help="the sha256 the prompt file must have")
        s.add_argument("--subset", type=Path, help="a subset manifest: score only its transcripts")
        if stage == "stage2":
            s.add_argument("--stage1", type=Path, required=True, help="the stage-1 output for these reads")
            s.add_argument("--screen-min", type=int, default=2)
            s.add_argument("--recall-check", type=int, default=1000, help="low-scored readouts checked per group")
            s.add_argument("--recall-by", nargs="*", default=["policy"], help="the reads fields that make a group")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--parser", choices=STAGE2_PARSERS, default="score_line",
                           help="what the reply ends with (the prompt's own answer format)")
            s.add_argument("--ids-file", type=Path, help="score only the selected readouts whose ids this file lists")
            s.add_argument("--task", choices=list(inputs.VIEWS), help="with --records: the task of the transcripts")
            s.add_argument("--records", action="append", metavar="POLICY=PATH",
                           help="show each readout with the request of its transcript: a policy's stored "
                                "transcripts (an eval folder or a records file); may be repeated")
            s.add_argument("--items", type=Path, metavar="<S>_items.json",
                           help="with --records: the items file the reads were read from; every stored answer "
                                "whose request is shown must be, token for token, the transcript its item holds")
        core.add_arguments(s)
    a = ap.parse_args(argv)
    if a.command == "subset":
        if a.out.exists():
            raise SystemExit(f"{a.out} exists: a subset is drawn once")
        manifest = draw_subset(a.reads, a.transcripts, a.seed)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(manifest, indent=1))
        print(json.dumps({k: v for k, v in manifest.items() if k != "keys"} | dict(transcripts=len(manifest["keys"]))))
        return 0
    records = getattr(a, "records", None)
    if len({records is None, getattr(a, "task", None) is None, getattr(a, "items", None) is None}) != 1:
        ap.error("--task, --records and --items go together")
    system = inputs.read_text(a.prompt, a.prompt_sha256)
    reads_sha = file_sha256(a.reads)
    keys, subset_sha = read_subset(a.subset, reads_sha)
    tasks, counts = inputs.reads_tasks(a.reads, keys, [f for f in getattr(a, "recall_by", []) if f != "policy"]
                                       + (["record_id"] if records else []))
    identity = dict(stage=a.command, reads=a.reads.name, reads_sha256=reads_sha, subset_sha256=subset_sha,
                    readouts_sha256=ids_sha256(t.id for t in tasks))
    report = dict(stage=a.command, reads=counts)
    asked = [t.id for t in tasks]  # the records the pass's inputs hold; an ids file takes a part of them
    if a.command == "stage2":
        meta_file = Path(str(a.stage1) + ".meta.json")
        if not meta_file.exists():
            raise SystemExit(f"no stage-1 output at {a.stage1}: run stage 1 first")
        stage1 = json.loads(meta_file.read_text())["identity"]
        if stage1.get("stage") != "stage1":
            raise SystemExit(f"{a.stage1} is not a stage-1 pass (its meta file says {stage1.get('stage')}): stage 2 "
                             "screens with the scores of stage 1")
        if stage1["reads_sha256"] != reads_sha:
            raise SystemExit(f"{a.stage1} was made for another reads file")
        if (stage1["subset_sha256"], stage1["readouts_sha256"]) != (subset_sha, identity["readouts_sha256"]):
            raise SystemExit(f"{a.stage1} is the stage-1 pass of other readouts than this stage 2's (another subset "
                             f"of the reads file's transcripts): stage 2 screens the readouts that its stage 1 scored")
        stage1_rows = core.read_pass(a.stage1)
        check_stage1_rows(a.stage1, stage1_rows, stage1, tasks)
        chosen, groups = select(tasks, stage1_rows, screen_min=a.screen_min,
                                recall_check=a.recall_check, by=a.recall_by, seed=a.seed)
        tasks = [core.Task(t.id, t.user, dict(t.meta, **chosen[t.id])) for t in tasks if t.id in chosen]
        asked = [t.id for t in tasks]  # stage 2: the readouts that are selected
        if records:
            tasks, shown = inputs.with_requests(a.task, tasks, records, a.items, a.reads, tools)
            identity.update(request_task=a.task, requests_sha256=shown.pop("requests_sha256"))
            report["requests"] = dict(task=a.task, **shown)
        said = dict(stage1=a.stage1.name, stage1_system_sha256=stage1["system"]["sha256"], screen_min=a.screen_min,
                    recall_check=a.recall_check, recall_by=a.recall_by, seed=a.seed)
        selection = json.dumps(dict(said, groups=groups, ids=chosen), indent=1)
        identity.update(said, selection_sha256=core.sha256(selection))
        listed = Path(str(a.out) + ".selection.json")
        if listed.exists() and listed.read_text() != selection:
            raise SystemExit(f"{listed} holds another selection: stage 1 or the selection settings changed. Give a "
                             "new output file, or the same settings.")
        listed.parent.mkdir(parents=True, exist_ok=True)
        listed.write_text(selection)
        report["selection"] = groups
        ids = inputs.read_ids(a.ids_file)
        if ids is not None:
            inputs.keep(ids, [t.id for t in tasks], "readouts selected for stage 2")
            tasks = [t for t in tasks if t.id in ids]
        if records:
            # the reads file must be the one the merge wrote beside the capture records. A folder merged before
            # the merge left a receipt has none: a pass that is finished there is read again, nothing more is asked
            tied = inputs.reads_receipt(a.reads, reads_sha)
            done = core.final(core.read_rows(a.out))
            left = sum(t.id not in done for t in tasks)
            if tied is None and left:
                raise SystemExit(f"{a.reads} has no receipt of its merge beside it "
                                 f"({inputs.receipt_file(a.reads).name}): nothing says that it is the reads file "
                                 f"the capture records were merged with, and {left} readouts would be asked with "
                                 f"their requests. Merge the set again into that folder (podrun.py merge writes "
                                 f"the receipt).")
            report["requests"]["receipt"] = tied or ("none beside the reads (a merge before receipts were written); "
                                                     "the pass is finished and nothing is asked")
    return core.run_pass(a, STAGE_GRADERS[a.command], tasks, system=system,
                         parse=PARSERS[getattr(a, "parser", "score_line")], identity=identity, report=report,
                         http_client=http_client, asked=asked)


if __name__ == "__main__":
    sys.exit(main())
