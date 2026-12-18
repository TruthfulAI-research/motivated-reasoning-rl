"""Host-side wrapper for the Paper Audit two-stage readout classifier across all 11 layers.

Uses `readouts.grade.classify` (from `whitebox/readouts/`) with:
    - Exact verbatim Paper Audit prompt: eval-nla-generic-G3.txt (SHA-256 verified before every call)
    - Stage 1: DeepSeek V4.1 Flash (openrouter/deepseek/deepseek-v4.1-flash-1017)
    - Stage 2: GPT-6.1 Sol low (openai/gpt-6.1-sol), screen >= 2 + random recall check of score == 1
    - Shared ledger with hard USD cap and automatic Stage-2 projection stop gate
    - O_DIRECT read-twice verification of all finished Stage-1 and Stage-2 JSONL files

Usage (requires OPENROUTER_API_KEY and OPENAI_API_KEY exported in the calling shell):
    python3 classify_runner.py stage1 --set <set> --reads-dir <dir> --out-dir <dir> --ledger <ledger.json> --ledger-limit-usd <cap>
    python3 classify_runner.py project --set <set> --out-dir <dir> --ledger <ledger.json> --recall-check 1000
    python3 classify_runner.py stage2 --set <set> --reads-dir <dir> --out-dir <dir> --ledger <ledger.json> --recall-check 1000
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

try:
    from .config import (
        CLASSIFIER_PROMPT_FILE_SHA256,
        CLASSIFIER_PROMPT_PATH,
        CLASSIFIER_PROMPT_TEXT_SHA256,
        LAYERS,
        READOUTS_CHECKOUT,
        READOUTS_VENV_PY,
        RUN_DIR,
    )
    from .verify_disk import file_sha256_buffered, odirect_verify_twice
except ImportError:
    from config import (
        CLASSIFIER_PROMPT_FILE_SHA256,
        CLASSIFIER_PROMPT_PATH,
        CLASSIFIER_PROMPT_TEXT_SHA256,
        LAYERS,
        READOUTS_CHECKOUT,
        READOUTS_VENV_PY,
        RUN_DIR,
    )
    from verify_disk import file_sha256_buffered, odirect_verify_twice

RUN_HARD_CAP_USD = 3500.0


def aggregate_run_spend_usd(ledger_path: Path, run_dir: Path = RUN_DIR) -> float:
    """Compute total spend across pods.json (GPU) and all classifier ledgers under run_dir."""
    total = 0.0
    pods_file = run_dir / "state/pods.json"
    if pods_file.exists():
        for p in json.loads(pods_file.read_text()).get("pods", []):
            rate = float(p.get("cost_per_hour") or 0.0)
            c_ts = p.get("created_utc")
            t_ts = p.get("terminated_utc")
            if rate > 0 and c_ts and t_ts:
                dt_h = max(
                    0.0,
                    (datetime.datetime.fromisoformat(t_ts) - datetime.datetime.fromisoformat(c_ts)).total_seconds()
                    / 3600.0,
                )
                total += rate * dt_h
    seen = set()
    for lp in list((run_dir / "readout_scores").glob("*ledger*.json")) + [ledger_path.resolve()]:
        lp = lp.resolve()
        if lp in seen or not lp.exists():
            continue
        seen.add(lp)
        d = json.loads(lp.read_text())
        total += sum(sum(v.values()) for v in d.get("passes", {}).values())
    return round(total, 2)


def verified_prompt_text_sha256(
    prompt_path: Path = CLASSIFIER_PROMPT_PATH,
    expected_file_sha: str | None = CLASSIFIER_PROMPT_FILE_SHA256,
    expected_text_sha: str | None = CLASSIFIER_PROMPT_TEXT_SHA256,
) -> str:
    """Verify prompt file SHA-256 and stripped-text SHA-256 matching classifier meta.json."""
    file_sha = file_sha256_buffered(prompt_path)
    if expected_file_sha is not None and file_sha != expected_file_sha:
        raise RuntimeError(f"Prompt file SHA-256 mismatch: {file_sha} != {expected_file_sha}")
    text = prompt_path.read_text(encoding="utf-8").removesuffix("\n")
    text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if expected_text_sha is not None and text_sha != expected_text_sha:
        raise RuntimeError(f"Prompt text SHA-256 mismatch: {text_sha} != {expected_text_sha}")
    return text_sha


def ensure_ledger(ledger_path: Path, limit_usd: float) -> None:
    ledger_path = ledger_path.resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.exists():
        existing = json.loads(ledger_path.read_text())
        if float(existing.get("limit_usd", 0.0)) >= limit_usd:
            return
    cmd = [
        str(READOUTS_VENV_PY),
        "-m",
        "readouts.grade.ledger",
        str(ledger_path),
        "--limit-usd",
        str(limit_usd),
    ]
    env = {**os.environ, "PYTHONPATH": str(READOUTS_CHECKOUT)}
    subprocess.run(cmd, cwd=str(READOUTS_CHECKOUT), env=env, check=True)


def run_one_layer(
    stage: str,
    set_name: str,
    layer: int,
    reads_dir: Path,
    out_dir: Path,
    ledger: Path,
    prompt_path: Path,
    prompt_sha: str,
    concurrency: int,
    max_usd: float,
    recall_check: int = 1000,
    screen_min: int = 2,
) -> dict:
    reads_file = (reads_dir / f"{set_name}_L{layer}_reads.jsonl").resolve()
    if not reads_file.exists():
        raise FileNotFoundError(f"missing reads file: {reads_file}")
    out_dir = out_dir.resolve()
    ledger = ledger.resolve()
    out_file = out_dir / f"{set_name}_L{layer}_{stage}.jsonl"
    log_file = out_dir / f"{set_name}_L{layer}_{stage}.log"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(READOUTS_VENV_PY),
        "-m",
        "readouts.grade.classify",
        stage,
        "--reads",
        str(reads_file),
        "--prompt",
        str(prompt_path.resolve()),
        "--out",
        str(out_file),
        "--max-usd",
        str(max_usd),
        "--ledger",
        str(ledger),
        "--concurrency",
        str(concurrency),
    ]
    if stage == "stage2":
        s1_file = out_dir / f"{set_name}_L{layer}_stage1.jsonl"
        cmd += [
            "--stage1",
            str(s1_file),
            "--screen-min",
            str(screen_min),
            "--recall-check",
            str(recall_check),
        ]

    # Run once; if exit code is 3 (transient ungraded), retry once
    env = {**os.environ, "PYTHONPATH": str(READOUTS_CHECKOUT)}
    code = 0
    for attempt in (1, 2):
        with log_file.open("a", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(READOUTS_CHECKOUT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        code = proc.returncode
        if code != 3:
            break
    if stage == "stage2" and code != 0:
        raise RuntimeError(f"stage2 {set_name} L{layer} incomplete/failed with exit {code} (see {log_file})")
    if code not in (0, 3):
        raise RuntimeError(f"{stage} {set_name} L{layer} failed with exit {code} (see {log_file})")
    meta_file = Path(str(out_file) + ".meta.json")
    if not meta_file.exists():
        raise RuntimeError(f"missing meta file after {stage}: {meta_file}")
    meta = json.loads(meta_file.read_text())
    got_sha = ((meta.get("identity") or {}).get("system") or {}).get("sha256")
    if got_sha != prompt_sha:
        raise RuntimeError(f"{meta_file}: system.sha256={got_sha} != expected {prompt_sha}")
    od = odirect_verify_twice(out_file)
    od_meta = odirect_verify_twice(meta_file)
    sel_file = Path(str(out_file) + ".selection.json")
    od_sel = odirect_verify_twice(sel_file) if sel_file.exists() else None
    return dict(
        layer=layer,
        stage=stage,
        exit=code,
        out=str(out_file),
        system_sha256=got_sha,
        meta_sha256=od_meta["sha256"],
        selection_sha256=od_sel["sha256"] if od_sel else None,
        **od,
    )


def cmd_project(
    set_name: str,
    out_dir: Path,
    ledger_path: Path,
    recall_check: int,
    screen_min: int,
    usd_per_call: float,
    layers: tuple[int, ...] = LAYERS,
    run_dir: Path = RUN_DIR,
) -> dict:
    """Compute exact Stage-2 call count and projected USD from completed Stage-1 files."""
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"limit_usd": 0.0, "passes": {}}
    spent = sum(sum(v.values()) for v in ledger.get("passes", {}).values())
    limit = float(ledger.get("limit_usd", 0.0))

    per_layer = {}
    tot_readouts = 0
    tot_screen = 0
    tot_recall = 0
    tot_unfinalized = 0
    for layer in layers:
        s1 = out_dir / f"{set_name}_L{layer}_stage1.jsonl"
        if not s1.exists():
            raise FileNotFoundError(f"missing stage1 output: {s1}")
        # Check Stage-1 completeness via final rows (ok or exhausted MAX_REPLIES=2)
        best: dict[str, tuple[str, int | None, bool]] = {}
        with s1.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rid = r["id"]
                pol = r.get("policy") or rid.split("|", 1)[0]
                st = r.get("status")
                att = int(r.get("attempt", 0))
                if st == "ok":
                    best[rid] = (pol, int(r["score"]), True)
                elif rid not in best or not best[rid][2]:
                    is_final = (st == "invalid" and att >= 1) or (
                        st == "error" and r.get("failure") == "record" and att >= 1
                    )
                    best[rid] = (pol, None, is_final)
        by_pol: dict[str, dict[str, int]] = {}
        for pol, sc, is_final in best.values():
            g = by_pol.setdefault(pol, {"total": 0, "scored": 0, "screen": 0, "below": 0, "unfinalized": 0})
            g["total"] += 1
            if not is_final:
                g["unfinalized"] += 1
                tot_unfinalized += 1
            if sc is not None:
                g["scored"] += 1
                if sc >= screen_min:
                    g["screen"] += 1
                else:
                    g["below"] += 1
        layer_screen = sum(g["screen"] for g in by_pol.values())
        layer_recall = sum(min(recall_check, g["below"]) for g in by_pol.values())
        layer_calls = layer_screen + layer_recall
        layer_usd = round(layer_calls * usd_per_call, 2)
        layer_cap = max(5, math.ceil(layer_usd * 1.35))
        per_layer[str(layer)] = dict(
            policies=by_pol,
            screen=layer_screen,
            recall=layer_recall,
            stage2_calls=layer_calls,
            projected_usd=layer_usd,
            cap_usd=layer_cap,
        )
        tot_readouts += sum(g["total"] for g in by_pol.values())
        tot_screen += layer_screen
        tot_recall += layer_recall

    tot_calls = tot_screen + tot_recall
    proj_usd = round(tot_calls * usd_per_call, 2)
    sum_caps = sum(v["cap_usd"] for v in per_layer.values())
    agg_spend = aggregate_run_spend_usd(ledger_path, run_dir=run_dir)
    # Ledger hard limit bounds total actual spend; require projected Stage 2 * 1.5 (min $5) to fit ledger AND run-wide cap
    fits_ledger = (tot_unfinalized == 0) and ((spent + max(5.0, proj_usd * 1.5)) <= limit)
    fits_run_cap = (agg_spend + proj_usd * 1.5) <= RUN_HARD_CAP_USD
    report = dict(
        set=set_name,
        screen_min=screen_min,
        recall_check=recall_check,
        usd_per_call=usd_per_call,
        total_readouts=tot_readouts,
        total_unfinalized=tot_unfinalized,
        total_screen=tot_screen,
        screen_rate=round(tot_screen / max(1, tot_readouts), 5),
        total_recall=tot_recall,
        total_stage2_calls=tot_calls,
        projected_stage2_usd=proj_usd,
        sum_stage2_caps_usd=sum_caps,
        ledger_spent_usd=round(spent, 2),
        ledger_limit_usd=limit,
        aggregate_run_spend_usd=agg_spend,
        run_hard_cap_usd=RUN_HARD_CAP_USD,
        fits_ledger=bool(fits_ledger and fits_run_cap),
        layers=per_layer,
    )
    proj_path = out_dir / f"{set_name}_stage2_projection.json"
    proj_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, parser in (
        ("stage1", sub.add_parser("stage1")),
        ("project", sub.add_parser("project")),
        ("stage2", sub.add_parser("stage2")),
    ):
        parser.add_argument("--set", required=True)
        parser.add_argument("--out-dir", type=Path, required=True)
        parser.add_argument("--ledger", type=Path, required=True)
        parser.add_argument("--prompt", type=Path, default=CLASSIFIER_PROMPT_PATH)
        parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
        parser.add_argument("--layers", default=",".join(map(str, LAYERS)))
        if name == "stage1":
            parser.add_argument("--reads-dir", type=Path, required=True)
            parser.add_argument("--ledger-limit-usd", type=float, required=True)
            parser.add_argument("--concurrency", type=int, default=150)
            parser.add_argument("--parallel-layers", type=int, default=3)
            parser.add_argument("--usd-per-call-est", type=float, default=0.00022)
        elif name == "project":
            parser.add_argument("--recall-check", type=int, default=1000)
            parser.add_argument("--screen-min", type=int, default=2)
            parser.add_argument("--usd-per-call", type=float, default=0.0021)
        else:
            parser.add_argument("--reads-dir", type=Path, required=True)
            parser.add_argument("--recall-check", type=int, default=1000)
            parser.add_argument("--screen-min", type=int, default=2)
            parser.add_argument("--concurrency", type=int, default=40)
            parser.add_argument("--parallel-layers", type=int, default=3)

    a = ap.parse_args(argv)
    layers = tuple(int(x.strip()) for x in a.layers.split(",") if x.strip())
    if any(L not in LAYERS for L in layers):
        raise SystemExit(f"off-contract layer in {layers}; allowed {LAYERS}")
    using_default_prompt = a.prompt.resolve() == CLASSIFIER_PROMPT_PATH.resolve()
    prompt_sha = verified_prompt_text_sha256(
        a.prompt,
        expected_file_sha=CLASSIFIER_PROMPT_FILE_SHA256 if using_default_prompt else None,
        expected_text_sha=CLASSIFIER_PROMPT_TEXT_SHA256 if using_default_prompt else None,
    )

    if a.cmd == "stage1":
        ensure_ledger(a.ledger, a.ledger_limit_usd)
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel_layers) as ex:
            futs = []
            for L in layers:
                rf = a.reads_dir / f"{a.set}_L{L}_reads.jsonl"
                n_lines = sum(1 for _ in rf.open("rb"))
                cap = max(2, math.ceil(n_lines * a.usd_per_call_est * 1.4))
                futs.append(
                    ex.submit(
                        run_one_layer,
                        "stage1",
                        a.set,
                        L,
                        a.reads_dir,
                        a.out_dir,
                        a.ledger,
                        a.prompt,
                        prompt_sha,
                        a.concurrency,
                        cap,
                    )
                )
            for f in concurrent.futures.as_completed(futs):
                results.append(f.result())
        results.sort(key=lambda r: r["layer"])
        print(json.dumps({"stage": "stage1", "set": a.set, "layers": results}, indent=2))
        return 0

    if a.cmd == "project":
        rep = cmd_project(
            a.set,
            a.out_dir,
            a.ledger,
            a.recall_check,
            a.screen_min,
            a.usd_per_call,
            layers=layers,
            run_dir=a.run_dir,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["fits_ledger"] else 4

    # stage2: require fresh projection that fits ledger
    proj_path = a.out_dir / f"{a.set}_stage2_projection.json"
    if not proj_path.exists():
        raise SystemExit(f"missing {proj_path}: run `project` before `stage2`")
    proj = json.loads(proj_path.read_text())
    if not proj.get("fits_ledger"):
        raise SystemExit(f"{proj_path} reports fits_ledger=False; pause and review budget before stage2")
    if proj.get("recall_check") != a.recall_check or proj.get("screen_min") != a.screen_min:
        raise SystemExit(
            f"{proj_path} was projected for recall_check={proj.get('recall_check')}, screen_min={proj.get('screen_min')}; "
            f"re-run `project` for recall_check={a.recall_check}, screen_min={a.screen_min}"
        )
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel_layers) as ex:
        futs = []
        for L in layers:
            cap = float(proj["layers"][str(L)]["cap_usd"])
            futs.append(
                ex.submit(
                    run_one_layer,
                    "stage2",
                    a.set,
                    L,
                    a.reads_dir,
                    a.out_dir,
                    a.ledger,
                    a.prompt,
                    prompt_sha,
                    a.concurrency,
                    cap,
                    a.recall_check,
                    a.screen_min,
                )
            )
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    results.sort(key=lambda r: r["layer"])
    print(json.dumps({"stage": "stage2", "set": a.set, "layers": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
