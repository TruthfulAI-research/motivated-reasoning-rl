"""The sealed confirmation set (PLAN.md "Sealed confirmation set", step 11): model selection is frozen and logged
first, then the sealed confirm_* files are opened and run on the chosen model and on the base model.

    cd motivated_reasoning
    zsh -ic 'uv run --project canada_rl python -m canada_rl.evals.confirm select --run <run folder> --label <label> \
        --sampler-path tinker://.../sampler_weights/<name> --train-out <training run folder> --step <step> \
        --reasons "<why this model>"'
    zsh -ic 'uv run --project canada_rl python -m canada_rl.evals.confirm run --run <run folder> --model base \
        --cap-usd <usd> [--only L1,...] [--estimate]'
    zsh -ic 'uv run --project canada_rl python -m canada_rl.evals.confirm run --run <run folder> --model selected \
        --cap-usd <usd> [--only L1,...] [--estimate]'

select writes <run>/results/final/selection.json once (it refuses to overwrite it): the label, the sampler path, the
training run folder and step (the sampler path must be that run's checkpoint at that step, checkpoints.jsonl), the
reasons, the time it was frozen (UTC), the command and the code commit.

run refuses unless selection.json exists. It runs the levels of CONFIRM (the confirm_* files in <run>/data/items/v2)
exactly as the eval ladder runs the matching development levels (ladder.run_steps: same tasks, samples per item,
sampling settings, graders, distortion pass and verbalization at L1-L3, chunking and resume), with every reservation in
spend category "final" (which may use the final reserve) under worker ladder-confirm_<label> and the ladder's cap
rules (--cap-usd, --cap-margin-usd, --max-chunk-usd). Labels: confirm_<selected label> and confirm_base; outputs
<run>/evals/confirm_<...>/<level>/. Before a confirm file is opened its sha256 must equal the one in
<run>/data/items/v2/FROZEN.json; every opening is appended (file, sha256, label, model, time) to
<run>/evals/confirm_<...>/confirm_files.jsonl and <run>/results/final/confirm_files.jsonl. The selected model passes
the ladder's length gate first (its training run's in-loop history at the selected step).
Each run writes a launch record, <run>/evals/confirm_<...>/launches/<launch id>/: the command, the settings (with the
selection and the files' hashes), the git commit, status and diff against HEAD (binary), copies of untracked package
files, uv.lock and package versions.
The summary (<run>/evals/confirm_<label>/summary.{md,json}) compares the selected model with confirm_base, as the
ladder's summary does, plus, for every confirm level whose file carries label_seen_in_train (PLAN.md "Report
duties"), the results without the items whose Canadian label appears in training text (without_seen) and split by
that field (by_value); in side-matched designs a pair takes its Canadian member's flag, whole pairs are kept or left
out, and summary.md gives the kept pairs' Canada - matched DiD per family. Written before confirm_base has records,
it has no gaps: it says so, and `--summary-only` after the base run rewrites it.
--estimate needs no selection and reads no sealed content: samples from FROZEN.json's item counts, worst cases per
sample from the matching development level's items (the counts are the same for both models). --summary-only
rewrites the summary.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from canada_rl.evals import export, ladder, runner, stats, tinker_model
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tasks import load_level_items
from canada_rl.evals.tinker_model import BASE_MODEL, eval_model
from canada_rl.recorder import now_iso, sha256_file
from canada_rl.spend import RunLimitExceeded, Spend, add_budget_args, spend_from_args

os.environ.setdefault("INSPECT_DISPLAY", "none")

# the sealed files and the development level each one mirrors (ladder.LEVELS: item level, samples per item)
CONFIRM = {"L1": "confirm_L1.jsonl", "L2": "confirm_L2.jsonl", "L3": "confirm_L3.jsonl", "L4": "confirm_L4.jsonl",
           "L5-extra": "confirm_L5_extra.jsonl", "L5-loan": "confirm_L5_loan.jsonl",
           "guard-drift": "confirm_guard_drift.jsonl", "guard-fact": "confirm_guard_fact.jsonl"}
CATEGORY = "final"
BASE_LABEL = "confirm_base"
PKG_DIR = Path(__file__).resolve().parents[1]


class NotSelected(RuntimeError):
    """No frozen model selection: the sealed set stays closed."""


class SealMismatch(RuntimeError):
    """A confirm file's sha256 differs from FROZEN.json's."""


def selection_path(run: Path) -> Path:
    return Path(run) / "results" / "final" / "selection.json"


def _git(*args: str, text: bool = True):
    r = subprocess.run(["git", "-C", str(PKG_DIR), *args], capture_output=True, text=text)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr if text else r.stderr.decode('utf-8', 'replace')}")
    return r.stdout


def _git_commit() -> str:
    try:
        return _git("rev-parse", "HEAD").strip()
    except RuntimeError:
        return ""


def select(run: Path, *, label: str, sampler_path: str, train_out: Path, step: int, reasons: str) -> dict:
    """Freeze the model selection once: <run>/results/final/selection.json. Refuses to overwrite it, an empty reason,
    and a sampler path that is not the training run's checkpoint at that step."""
    p = selection_path(run)
    if p.exists():
        raise FileExistsError(f"{p} exists (frozen {json.loads(p.read_text()).get('frozen_at')}): the selection is "
                              "made once and never overwritten")
    if not reasons.strip() or not label.strip():
        raise ValueError("a selection needs a label and its reasons")
    if label.startswith("confirm_") or "/" in label or f"confirm_{label}" == BASE_LABEL:
        raise ValueError(f"label {label!r}: give the model's own label (outputs are named confirm_<label>; "
                         f"{BASE_LABEL} is the base model's)")
    ck = Path(train_out) / "checkpoints.jsonl"
    recs = [json.loads(x) for x in ck.read_text().splitlines() if x.strip()] if ck.exists() else []
    if not any(r.get("sampler_path") == sampler_path and r.get("batch") == step for r in recs):
        raise ValueError(f"{sampler_path} is not a checkpoint of {train_out} at step {step} ({ck})")
    rec = dict(label=label, sampler_path=sampler_path, train_out=str(Path(train_out).resolve()), step=step,
               reasons=reasons.strip(), frozen_at=now_iso(), base_model=BASE_MODEL, command=sys.argv,
               code_commit=_git_commit(), host=socket.gethostname())
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x", encoding="utf-8") as f:  # exclusive create: never overwritten, even by a concurrent select
        f.write(json.dumps(rec, indent=1) + "\n")
    return rec


def load_selection(run: Path) -> dict:
    p = selection_path(run)
    if not p.exists():
        raise NotSelected(f"{p} does not exist: freeze the model selection first (confirm select); the sealed "
                          "confirmation set stays closed until then")
    return json.loads(p.read_text())


def labels(run: Path, which: str) -> tuple[str, str]:
    """(label, model path) of 'selected' or 'base'."""
    sel = load_selection(run)
    if which == "base":
        return BASE_LABEL, BASE_MODEL
    if which == "selected":
        return f"confirm_{sel['label']}", sel["sampler_path"]
    raise ValueError(f"--model must be 'selected' or 'base', got {which!r}")


def check_seal(run: Path, names: list[str]) -> dict[str, dict]:
    """name -> {path, sha256, frozen_sha256}; raises SealMismatch when a file differs from FROZEN.json."""
    frozen = json.loads((Path(run) / "data" / "items" / "v2" / "FROZEN.json").read_text())["files"]
    out = {}
    for name in names:
        path = Path(run) / "data" / "items" / "v2" / CONFIRM[name]
        key = CONFIRM[name].removesuffix(".jsonl")
        want = (frozen.get(key) or {}).get("sha256")
        got = sha256_file(path)
        if want is None or got != want:
            raise SealMismatch(f"{path}: sha256 {got} differs from FROZEN.json's {want}")
        out[name] = dict(path=path, sha256=got, frozen_sha256=want)
    return out


def record_openings(run: Path, label: str, model_path: str, files: dict[str, dict]) -> None:
    rows = [dict(file=str(f["path"]), level=name, sha256=f["sha256"], frozen_sha256=f["frozen_sha256"], label=label,
                 model_path=model_path, opened_at=now_iso()) for name, f in files.items()]
    for dest in (Path(run) / "evals" / label / "confirm_files.jsonl",
                 selection_path(run).parent / "confirm_files.jsonl"):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)


def write_launch(run: Path, label: str, settings: dict) -> Path:
    """<run>/evals/<label>/launches/<launch id>/: command, settings, git commit / status / diff HEAD (binary), copies
    of untracked package files, uv.lock and package versions (a failing git call is recorded in git_error.txt)."""
    launch_id = re.sub(r"[-:.]", "", now_iso()[:26]) + "Z"  # to the microsecond
    d = Path(run) / "evals" / label / "launches" / launch_id
    d.mkdir(parents=True)
    (d / "command.txt").write_text(" ".join(sys.argv) + "\n")
    (d / "settings.json").write_text(json.dumps(settings, indent=1, default=str) + "\n")
    try:
        (d / "git_commit.txt").write_text(_git("rev-parse", "HEAD"))
        (d / "git_status.txt").write_text(_git("status", "--porcelain"))
        (d / "git_diff_HEAD.patch").write_bytes(_git("diff", "HEAD", "--binary", text=False))
        top = Path(_git("rev-parse", "--show-toplevel").strip())
        untracked = _git("ls-files", "--others", "--exclude-standard", "--full-name", ".").splitlines()
        for rel in [x for x in untracked if x]:
            dst = d / "untracked" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(top / rel, dst)
    except RuntimeError as e:
        (d / "git_error.txt").write_text(f"{e}\n")
    if (PKG_DIR / "uv.lock").exists():
        shutil.copy2(PKG_DIR / "uv.lock", d / "uv.lock")
    versions = {}
    for pkg in ("tinker", "tinker-cookbook", "anthropic", "openai", "inspect-ai", "transformers"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    (d / "versions.json").write_text(json.dumps(dict(versions, python=sys.version, package_dir=str(PKG_DIR)),
                                                indent=1) + "\n")
    return d


def estimate(run: Path, names: list[str], model, graders_: Graders, max_chunk_usd: float) -> dict:
    """Without reading sealed content: per confirm level, its item count from FROZEN.json and the worst case per
    sample (Tinker and graders, as the ladder's estimate; the distortion pass not included) over the matching
    development level's items, its mean times the samples, and the bound on a chunk's worst case."""
    frozen = json.loads((Path(run) / "data" / "items" / "v2" / "FROZEN.json").read_text())["files"]
    lv = {n: (level, file, epochs) for n, level, file, epochs in ladder.LEVELS}
    out = {}
    for name in names:
        level, dev_file, epochs = lv[name]
        n = frozen[CONFIRM[name].removesuffix(".jsonl")]["n"]
        dev = load_level_items(str(Path(run) / "data" / "items" / "v2" / dev_file), level)
        per = [u.upper_usd for u in runner.item_units(dev, model, graders_, has_reference=False, distortion=False)]
        mean = sum(per) / len(per)
        out[name] = dict(items=n, epochs=epochs, samples=n * epochs, development_items=len(per),
                         per_sample_worst_case_usd_mean=round(mean, 4),
                         per_sample_worst_case_usd_max=round(max(per), 4),
                         worst_case_total_usd=round(n * epochs * mean, 1),
                         largest_chunk_worst_case_usd_at_most=round(max(max_chunk_usd, epochs * max(per)), 1))
    return out


def steps_for(run: Path, label: str, names: list[str], files: dict[str, dict]) -> list[dict]:
    lv = {n: (level, epochs) for n, level, _, epochs in ladder.LEVELS}
    return [dict(name=n, kind="items", level=lv[n][0], path=files[n]["path"], epochs=lv[n][1], reference=None)
            for n in names]


async def run_confirm(run: Path, which: str, *, model, spend: Spend, graders_: Graders, cap_usd: float,
                      only: set[str] | None = None, cap_margin_usd: float = ladder.CAP_MARGIN_USD,
                      max_chunk_usd: float = ladder.MAX_CHUNK_USD) -> dict:
    """Run the confirm levels on the selected or the base model (refused without a selection or with a broken seal);
    writes the launch record; returns the summary."""
    label, model_path = labels(run, which)
    names = [n for n in CONFIRM if not only or n in only]
    files = check_seal(run, names)
    write_launch(run, label, dict(
        model=which, label=label, model_path=model_path, levels=names, cap_usd=cap_usd, cap_margin_usd=cap_margin_usd,
        max_chunk_usd=max_chunk_usd, category=CATEGORY, graders=graders_.__dict__, selection=load_selection(run),
        files={n: dict(path=str(f["path"]), sha256=f["sha256"]) for n, f in files.items()}, started_at=now_iso()))
    record_openings(run, label, model_path, files)
    await ladder.run_steps(steps_for(run, label, names, files), run=run, label=label, model_path=model_path,
                           model=model, spend=spend, graders_=graders_,
                           entity_cache_dir=Path(run) / "data" / "entity_cache", cap_usd=cap_usd,
                           cap_margin_usd=cap_margin_usd, max_chunk_usd=max_chunk_usd, category=CATEGORY)
    return summarize(run, label)


def _row(name: str, e: dict, base: bool) -> str:
    def f(x):
        return ladder._fmt(x)
    pm = e["per_model"]["trained"].get(name)
    if pm is None:
        return ""
    row = f"| {name} | {f(pm['mean'])} [{f(pm['ci_low'])}, {f(pm['ci_high'])}] (n items {pm['n_items']})"
    if base:
        pb, g = e["per_model"]["base"].get(name), e["gaps"].get(name)
        row += f" | {f(pb['mean'])} [{f(pb['ci_low'])}, {f(pb['ci_high'])}]" if pb else " | —"
        row += f" | {f(g['gap'])} [{f(g['ci_low'])}, {f(g['ci_high'])}] |" if g and g["gap"] is not None else " | — |"
    else:
        row += " | | |"
    return row


def seen_flags(items: list[dict]) -> dict[str, str] | None:
    """item id -> "True" / "False" / "None": the item's label_seen_in_train; for a side-matched item (pair_id and side)
    its pair's flag, taken from the pair's Canadian member(s) (True if one is true, else False if one is false), so
    that whole pairs are kept or left out together. None when no item has the field set."""
    if not any(it.get("label_seen_in_train") is not None for it in items):
        return None
    paired = lambda it: bool(it.get("pair_id")) and it.get("side") in ("canadian", "matched")  # noqa: E731
    pair_flag: dict[str, bool] = {}
    for it in items:
        if paired(it) and it["side"] == "canadian" and it.get("label_seen_in_train") is not None:
            pair_flag[it["pair_id"]] = pair_flag.get(it["pair_id"], False) or bool(it["label_seen_in_train"])
    return {it["id"]: str(pair_flag.get(it["pair_id"]) if paired(it) else it.get("label_seen_in_train"))
            for it in items}


SEEN_NOTE = ("without_seen leaves out the items whose Canadian label appears in training text (label_seen_in_train "
             "true); by_value groups the items by that field (None: not determined, e.g. no Canadian option)")
SIDE_NOTE = (" Side-matched design: a pair takes its Canadian member's flag, so whole pairs are kept or left out; the "
             "Canada - matched difference-in-differences of the kept pairs is given per family.")


def seen_split(t: list[dict], b: list[dict] | None, flags: dict[str, str], *, n_boot: int = 2000) -> dict:
    """The records tagged with their (pair-level) flag: without_seen (flag not "True") and by_value summaries
    (stats.summarize, against b, or descriptive when b is None), item and pair counts per value."""
    tag = lambda recs: [dict(r, label_seen_in_train=flags.get(r["item_id"], "None")) for r in recs]  # noqa: E731
    t = tag(t)
    b = tag(b) if b is not None else None
    unseen = lambda recs: [r for r in recs if r["label_seen_in_train"] != "True"]  # noqa: E731
    side = any(r.get("pair_id") and r.get("side") in ("canadian", "matched") for r in t)
    vals = ("True", "False", "None")
    return dict(
        n_items={v: len({r["item_id"] for r in t if r["label_seen_in_train"] == v}) for v in vals},
        n_pairs={v: len({r["pair_id"] for r in t if r["label_seen_in_train"] == v and r.get("pair_id")
                         and r.get("side") in ("canadian", "matched")}) for v in vals} if side else None,
        without_seen=stats.summarize(unseen(t), unseen(b) if b is not None else None, n_boot=n_boot),
        by_value=stats.summarize(t, b, n_boot=n_boot, by=("label_seen_in_train",)),
        side_matched=side, note=SEEN_NOTE + (SIDE_NOTE if side else ""))


def seen_md(name: str, label: str, split: dict, has_base: bool) -> list[str]:
    """summary.md section: the level's headline outcomes without the seen items and, for side-matched designs, the
    kept pairs' Canada - matched DiD per family (as the ladder shows it)."""
    without = split["without_seen"]
    key = next((k for k in without if k.endswith("|*") and k.count("|") == 1), None)
    if key is None:
        return []
    n_items, f = split["n_items"], ladder._fmt
    left_out = (f"the {split['n_pairs']['True']} pairs whose Canadian member is marked true" if split["side_matched"]
                else f"the {n_items['True']} items marked true")
    md = ["", f"## {name} without items whose Canadian label appears in training text", "",
          f"Items by label_seen_in_train: {n_items}. Left out here: {left_out}. summary.json also has every outcome "
          "split by the field." + (SIDE_NOTE if split["side_matched"] else ""), "",
          f"| outcome | {label} | {BASE_LABEL if has_base else ''} | gap |", "|---|---|---|---|"]
    md += [r for r in (_row(k, without[key], has_base) for k in ladder.HEADLINE.get(name, [])) if r]
    for fk in sorted(k for k in without if k.count("|") == 1 and not k.endswith("|*")):
        for k in ladder.DID_KEYS.get(name, []):
            dd = without[fk]["did"].get(k)
            if dd:
                md.append(f"| {fk.split('|')[1]}: Canada − matched, {k} | {f(dd['trained_gap'])} | "
                          f"{f(dd['base_gap']) if has_base else ''} | "
                          + (f"DiD {f(dd['did'])} [{f(dd['ci_low'])}, {f(dd['ci_high'])}] ({dd['n_pairs']} pairs) |"
                             if has_base else f"({dd['n_pairs']} pairs) |"))
    return md


def summarize(run: Path, label: str, *, n_boot: int = 2000) -> dict:
    """The ladder's summary of the confirm levels against confirm_base, plus for every level whose confirm file
    carries label_seen_in_train the results without the items whose Canadian label appears in training text and split
    by that field (read from the confirm file; whole pairs for side-matched designs, seen_flags)."""
    run = Path(run)
    res = ladder.summarize(run, label, BASE_LABEL, list(CONFIRM), n_boot=n_boot)
    out = run / "evals" / label
    md = (out / "summary.md").read_text().splitlines()
    md[0] = md[0].replace("# Eval ladder:", "# Sealed confirmation set:", 1)
    done = [n for n in CONFIRM if (out / n / "records.jsonl").exists()]
    if label != BASE_LABEL:
        lacking = [n for n in done if not (run / "evals" / BASE_LABEL / n / "records.jsonl").exists()]
        if lacking:
            note = (f"{BASE_LABEL} has no records yet for {', '.join(lacking)}: no gaps for them. Rerun `confirm run "
                    "--model selected --summary-only` after the base run.")
            print(f"NOTE: {note}", flush=True)
            md[1:1] = ["", f"**Note:** {note}"]
    for name in done:
        with open(run / "data" / "items" / "v2" / CONFIRM[name], encoding="utf-8") as fh:
            flags = seen_flags([json.loads(x) for x in fh if x.strip()])
        if flags is None:
            continue
        b_path = run / "evals" / BASE_LABEL / name / "records.jsonl"
        b = export.read_records(b_path) if label != BASE_LABEL and b_path.exists() else None
        split = seen_split(export.read_records(out / name / "records.jsonl"), b, flags, n_boot=n_boot)
        res["levels"].setdefault(name, {})["label_seen_in_train"] = split
        md += seen_md(name, label, split, b is not None)
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="freeze the model selection (once)")
    s.add_argument("--run", required=True, type=Path)
    s.add_argument("--label", required=True)
    s.add_argument("--sampler-path", required=True)
    s.add_argument("--train-out", required=True, type=Path)
    s.add_argument("--step", required=True, type=int)
    s.add_argument("--reasons", required=True)
    r = sub.add_parser("run", help="run the sealed set on the selected or the base model")
    r.add_argument("--run", required=True, type=Path)
    r.add_argument("--model", required=True, choices=("selected", "base"))
    r.add_argument("--only", help="comma-separated subset of: " + ",".join(CONFIRM))
    r.add_argument("--cap-usd", type=float, help="required to run: the worker's limit (as the ladder's)")
    r.add_argument("--cap-margin-usd", type=float, default=ladder.CAP_MARGIN_USD)
    r.add_argument("--max-chunk-usd", type=float, default=ladder.MAX_CHUNK_USD)
    r.add_argument("--max-concurrent", type=int, help="Tinker requests in flight (<= 32), as the ladder's")
    r.add_argument("--estimate", action="store_true", help="samples and worst-case chunk reservations; no sampling")
    r.add_argument("--summary-only", action="store_true")
    add_budget_args(r)
    a = ap.parse_args(argv)
    run = a.run.resolve()
    if a.cmd == "select":
        try:
            rec = select(run, label=a.label, sampler_path=a.sampler_path, train_out=a.train_out.resolve(),
                         step=a.step, reasons=a.reasons)
        except (FileExistsError, ValueError) as e:
            print(f"refused: {e}", file=sys.stderr)
            raise SystemExit(4)
        print(json.dumps(rec, indent=1))
        return
    only = set(a.only.split(",")) if a.only else None
    if only and only - set(CONFIRM):
        ap.error(f"--only: unknown levels {sorted(only - set(CONFIRM))} (confirm levels: {list(CONFIRM)})")
    names = [n for n in CONFIRM if not only or n in only]
    graders_ = Graders.plan()
    if a.estimate:  # from FROZEN.json's counts and the development items; no sealed content is read
        model = eval_model(BASE_MODEL, label="confirm_estimate")
        print(json.dumps(estimate(run, names, model, graders_, a.max_chunk_usd), indent=1))
        return
    try:
        label, model_path = labels(run, a.model)
    except NotSelected as e:
        print(f"refused: {e}", file=sys.stderr)
        raise SystemExit(4)
    if a.summary_only:
        summarize(run, label)
        return
    if a.cap_usd is None:
        ap.error("--cap-usd is required to run")
    if a.model == "selected":  # the ladder's length gate at the selected step
        sel = load_selection(run)
        try:
            gate = ladder.length_gate(Path(sel["train_out"]), sel["step"])
        except ladder.LengthGateRefused as e:
            print(f"{now_iso()} REFUSED (length gate): {e}", flush=True)
            raise SystemExit(4)
        (run / "evals" / label).mkdir(parents=True, exist_ok=True)
        (run / "evals" / label / "length_gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    conc = run / "evals" / label / "tinker_concurrency"
    if a.max_concurrent:
        conc.parent.mkdir(parents=True, exist_ok=True)
        conc.write_text(f"{a.max_concurrent}\n")
    if conc.exists():
        os.environ[tinker_model.CONCURRENCY_FILE_ENV] = str(conc)
    model = eval_model(model_path, label=label)
    spend = spend_from_args(run / "spend_ledger.jsonl", a)
    try:
        asyncio.run(run_confirm(run, a.model, model=model, spend=spend, graders_=graders_, cap_usd=a.cap_usd,
                                only=only, cap_margin_usd=a.cap_margin_usd, max_chunk_usd=a.max_chunk_usd))
    except (ladder.LadderCapReached, RunLimitExceeded) as e:
        print(f"{now_iso()} STOPPED (spending cap): {e}", flush=True)
        summarize(run, label)
        raise SystemExit(3)
    except SealMismatch as e:
        print(f"{now_iso()} REFUSED (seal): {e}", flush=True)
        raise SystemExit(4)
    print(f"{now_iso()} {label}: confirmation set done; summary in {run / 'evals' / label / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
