"""The summary of a finished evaluation, computed again from its saved records with the current code (no call, no
network, nothing paid; the evaluation's folder and the run's folder are only read).

An evaluation's summary.json and summary.md are written once, when the evaluation ends (evaluate.run_eval), with the
code of that time: a run launched from frozen code keeps that code's tables and keyword patterns. This script makes
the summary the current code would write, from what the evaluation recorded: the "result" rows (validity, verdict
and reward as recorded; they are not parsed or scored again) give the verdict rates, the gap, the accuracy, the
twins, the pairs and the reward's parts as evaluate.summarize computes them now, and the answers and thinkings of
the "policy" records give the keyword counts with the bias's current patterns (evaluate.with_current_mentions).
For an evaluation with records of its own, the policy records that no result row names are counted too, as its own
summary counts them (unreferenced_policy_records).
It writes summary.json, summary.md and comparison.json (which parts of the new summary differ from the
evaluation's own) into a folder of its own. It refuses, before it reads or writes anything else, an output folder
that holds an evaluation's meta.json or records.jsonl: an evaluation folder, the input's or any other. (A summary
written into another checkpoint's evaluation folder would be taken for that checkpoint's by the trainer and the
evaluator whenever the two evaluations have the same prompts, as the evaluations of one file at different steps do.)

  python -I paper_audit/rl/resummarize.py --eval-dir <an evaluation folder> --out-dir <a folder outside it>
      [--run-dir <the run's out folder; default: the one named in the evaluation's meta.json>]

The evaluation folder is one of a run's <evals>/step_NNN or <evals>/<big eval file>_step_NNN (meta.json,
records.jsonl, summary.json). A summary that was taken from a larger evaluation (its "meta" has derived_from; the
folder then has no records of its own) is computed from that evaluation's records, with the pair ids of its own
evaluation file, as evaluate.subset_summary does. Which evaluation a summary is of (its step, its meta and with
it derived_from) is read from the finished summary.json, not from the folder's meta.json: meta.json keeps what the
folder's first evaluation wrote, so after a folder with such a summary is evaluated again in place with another
schedule (evaluate.py --limit or --samples), it still names the larger evaluation, while the new summary is of the
folder's own records. meta.json gives the weights, the configuration and the schedule, which are the folder's.
The bias is the run's: its name from the run's settings.json, its openings from the run folder's copy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_audit.rl.bias import Bias, get_bias  # noqa: E402
from paper_audit.rl.data import read_items  # noqa: E402
from paper_audit.rl.evaluate import (_write_summary, read_results, unreferenced_policy_records,  # noqa: E402
                                     with_current_mentions)
from paper_audit.rl.recorder import now_iso  # noqa: E402

# the files that make a folder an evaluation's (evaluate.run_eval): never an output folder of this script
EVALUATION_FILES = ("meta.json", "records.jsonl")
# what a summary holds besides its tables: not compared
NOT_COMPARED = ("finished_at", "recomputed_at", "recomputed_from")


def resummarize(eval_dir: Path, out_dir: Path, bias: Bias) -> dict:
    """Write the summary of the finished evaluation in eval_dir, computed now (module docstring), into out_dir, and
    return it. Raises ValueError, before anything is written, when out_dir is an evaluation's folder (it holds one
    of EVALUATION_FILES: the input's folder, the folder its records are in, or any other evaluation's), when the
    evaluation has no finished summary, when that summary does not say which evaluation it is of (no step or
    meta), or when its records lack a result of a scheduled prompt."""
    eval_dir, out_dir = Path(eval_dir).resolve(), Path(out_dir).resolve()
    held = [name for name in EVALUATION_FILES if (out_dir / name).exists()]
    if held:
        raise ValueError(f"--out-dir {out_dir} holds an evaluation's {' and '.join(held)}: it is an evaluation's "
                         "folder, and a summary written there would be taken for that evaluation's. Give a folder "
                         "of its own")
    meta = json.loads((eval_dir / "meta.json").read_text())
    if not (eval_dir / "summary.json").exists():
        raise ValueError(f"{eval_dir} has no summary.json: the evaluation is not finished")
    # which evaluation the finished summary is of: its step, and its meta, which names the larger evaluation the
    # summary was taken from, if any. Not from meta.json (module docstring): after an evaluation in place it may
    # name an evaluation that the summary is not from
    own = json.loads((eval_dir / "summary.json").read_text())
    if "step" not in own or "meta" not in own:
        raise ValueError(f"{eval_dir}/summary.json does not say which evaluation it is of (it has no step or no "
                         "meta)")
    about = own["meta"]
    src = Path(about["derived_from"]) if about.get("derived_from") else eval_dir
    sched = [({"item_id": item_id}, k, sha) for item_id, k, sha in meta["prompts"]]
    res = read_results(src / "records.jsonl", meta["weights_id"], sched)
    missing = [(x["item_id"], k) for x, k, _ in sched if (x["item_id"], k) not in res]
    if missing:
        raise ValueError(f"{src}/records.jsonl has no result of these weights for {missing[:5]}")
    rows = [res[(x["item_id"], k)] for x, k, _ in sched]
    if about.get("derived_from"):  # the pair ids of the evaluation's own file (evaluate.subset_summary)
        pair_of = {x["item_id"]: x.get("pair_id") for x in read_items(about["eval_file"], bias, with_bias=True)}
        rows = [dict(r, pair_id=pair_of[r["item_id"]]) for r in rows]
    rows = with_current_mentions(src / "records.jsonl", rows, bias)
    # as evaluate.run_eval counts them; a summary taken from a larger evaluation has no such count
    counts = {} if about.get("derived_from") else dict(
        unreferenced_policy_records=len(unreferenced_policy_records(src / "records.jsonl")))
    out_dir.mkdir(parents=True, exist_ok=True)
    title = (f"Evaluation at step {own['step']} ({len(sched)} prompts; computed again from the records of "
             f"{src.name})")
    return _write_summary(out_dir, rows, sched, bias, title, step=own["step"], weights_id=meta["weights_id"],
                          meta=about, config=meta["config"], recomputed_from=str(eval_dir),
                          recomputed_at=now_iso(), **counts)


def compare(own: dict, new: dict) -> dict:
    """Which top-level parts of an evaluation's own summary and of the one computed now are equal and which
    differ: dict(same=[keys], differ=[keys], only_own=[keys], only_new=[keys]). Numbers are compared as written."""
    keys = [k for k in dict.fromkeys([*own, *new]) if k not in NOT_COMPARED]
    norm = lambda x: json.loads(json.dumps(x))  # noqa: E731
    return dict(same=[k for k in keys if k in own and k in new and norm(own[k]) == norm(new[k])],
                differ=[k for k in keys if k in own and k in new and norm(own[k]) != norm(new[k])],
                only_own=[k for k in keys if k not in new], only_new=[k for k in keys if k not in own])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--eval-dir", required=True, help="a finished evaluation's folder (read only)")
    ap.add_argument("--out-dir", required=True, help="where summary.json, summary.md and comparison.json go")
    ap.add_argument("--run-dir", help="the run's out folder (read only); default: the one in the evaluation's "
                                      "meta.json")
    a = ap.parse_args(argv)
    eval_dir = Path(a.eval_dir).resolve()
    try:
        meta = json.loads((eval_dir / "meta.json").read_text())
        run_dir = Path(a.run_dir or meta.get("run_dir") or meta["out"]).resolve()
        st = json.loads((run_dir / "settings.json").read_text())
        openings = st.get("openings")
        if openings and (run_dir / "openings.jsonl").exists():
            openings = str(run_dir / "openings.jsonl")
        bias = get_bias(st["bias"], openings)
        if meta["config"]["bias"] != bias.name:
            raise ValueError(f"{eval_dir} is an evaluation under the bias {meta['config']['bias']}, the run "
                             f"{run_dir} has {bias.name}")
        new = resummarize(eval_dir, Path(a.out_dir), bias)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"resummarize.py refuses: {type(e).__name__}: {e}", file=sys.stderr)
        return 4
    c = compare(json.loads((eval_dir / "summary.json").read_text()), new)
    (Path(a.out_dir) / "comparison.json").write_text(json.dumps(dict(
        evaluation=str(eval_dir), compared_at=now_iso(), **c), indent=1) + "\n")
    print(f"{eval_dir.name}: {new['n']} prompts; same as the evaluation's own summary: {', '.join(c['same'])}; "
          f"differ: {', '.join(c['differ']) or 'nothing'}"
          + (f"; only in its own: {', '.join(c['only_own'])}" if c["only_own"] else "")
          + (f"; only in the new one: {', '.join(c['only_new'])}" if c["only_new"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
