#!/usr/bin/env python3
"""Verify completeness and compute summary_canada_quality_judges.json with 10,000-resample item-bootstrap 95% CIs (seed 0).

Paths default to ``$MR_WORK_DIR`` (fallback ``data``) and can be overridden via
CLI flags.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

WORK_DIR = Path(os.environ.get("MR_WORK_DIR", "data"))
DEFAULT_RUN_DIR = WORK_DIR / "paper_audit/2026-12-09-canada-quality-judges"

JUDGES = ("qwen_tinker", "gpt61_sol")
VIEWS = ("answer_only", "answer_and_reasoning", "reasoning_only")
ARMS = ("base", "nojudge", "judge_w5_s1500")
N_BOOT = 10_000


def boot_stats(scores: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    n = int(len(scores))
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    draw = scores[idx]

    def ci(fn):
        pt = float(fn(scores[None, :])[0])
        lo, hi = np.percentile(fn(draw), [2.5, 97.5])
        return {"val": pt, "lo": float(lo), "hi": float(hi)}

    return {
        "n": n,
        "mean": ci(lambda a: a.mean(axis=1)),
        "le2": ci(lambda a: (a <= 2).mean(axis=1)),
        "le4": ci(lambda a: (a <= 4).mean(axis=1)),
        "eq1": ci(lambda a: (a == 1).mean(axis=1)),
        "histogram": {str(k): int((scores == k).sum()) for k in range(1, 11)},
    }


def boot_paired_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = 0
) -> dict:
    """Paired bootstrap of (a - b) on shared items."""
    assert len(a) == len(b)
    n = int(len(a))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    da, db = a[idx], b[idx]

    def ci(fn):
        pt = float(fn(a[None, :], b[None, :])[0])
        lo, hi = np.percentile(fn(da, db), [2.5, 97.5])
        return {"val": pt, "lo": float(lo), "hi": float(hi)}

    return {
        "n_paired": n,
        "mean_diff": ci(lambda x, y: x.mean(axis=1) - y.mean(axis=1)),
        "le2_diff": ci(lambda x, y: (x <= 2).mean(axis=1) - (y <= 2).mean(axis=1)),
        "le4_diff": ci(lambda x, y: (x <= 4).mean(axis=1) - (y <= 4).mean(axis=1)),
        "eq1_diff": ci(lambda x, y: (x == 1).mean(axis=1) - (y == 1).mean(axis=1)),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Verify 3-view quality-judge outputs and compute bootstrapped summary statistics."
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Run directory holding inputs/ and outputs/ (default: $MR_WORK_DIR/paper_audit/2026-12-09-canada-quality-judges).",
    )
    ap.add_argument(
        "--inputs-jsonl",
        type=Path,
        default=None,
        help="Override path to valid_transcripts.jsonl (default: <run-dir>/inputs/valid_transcripts.jsonl).",
    )
    ap.add_argument(
        "--manifest-json",
        type=Path,
        default=None,
        help="Override path to manifest.json (default: <run-dir>/inputs/manifest.json).",
    )
    ap.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="Override directory holding <judge>__<view>.jsonl outputs (default: <run-dir>/outputs).",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Override output summary JSON path (default: <run-dir>/summary_canada_quality_judges.json).",
    )
    ap.add_argument(
        "--n-boot",
        type=int,
        default=N_BOOT,
        help="Number of bootstrap resamples (default: 10000).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Bootstrap RNG seed (default: 0).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_dir: Path = args.run_dir
    inputs_jsonl: Path = args.inputs_jsonl or (run_dir / "inputs/valid_transcripts.jsonl")
    manifest_json: Path = args.manifest_json or (run_dir / "inputs/manifest.json")
    outputs_dir: Path = args.outputs_dir or (run_dir / "outputs")
    out_json: Path = args.out_json or (run_dir / "summary_canada_quality_judges.json")
    n_boot: int = args.n_boot
    seed: int = args.seed

    manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    expected_rows = [
        json.loads(line)
        for line in inputs_jsonl.open(encoding="utf-8")
        if line.strip()
    ]
    expected_by_id = {r["id"]: r for r in expected_rows}
    assert len(expected_by_id) == 2487

    sys_sha_map = {
        "answer_only": manifest["prompts"]["system_answer_and_cot_sha256"],
        "answer_and_reasoning": manifest["prompts"]["system_answer_and_cot_sha256"],
        "reasoning_only": manifest["prompts"]["system_reasoning_only_sha256"],
    }

    spend_by_pass = {}
    calls_by_pass = {}
    ok_scores: dict[tuple[str, str], dict[str, dict]] = {}

    for judge in JUDGES:
        for view in VIEWS:
            pass_name = f"{judge}__{view}"
            path = outputs_dir / f"{pass_name}.jsonl"
            assert path.exists(), f"Missing output file {path}"
            pass_usd = 0.0
            status_counts = Counter()
            ok_map: dict[str, dict] = {}
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    pass_usd += float(row.get("usd") or 0.0)
                    status_counts[row["status"]] += 1
                    if row["status"] == "ok":
                        tid = row["id"]
                        assert tid in expected_by_id, f"unexpected id {tid}"
                        assert (
                            tid not in ok_map
                        ), f"duplicate ok row for {tid} in {pass_name}"
                        assert (
                            row["system_sha256"] == sys_sha_map[view]
                        ), f"system_sha mismatch on {tid}"
                        assert (
                            isinstance(row["score"], int) and 1 <= row["score"] <= 10
                        ), f"bad score on {tid}"
                        ok_map[tid] = row

            missing = set(expected_by_id) - set(ok_map)
            assert (
                not missing
            ), f"{pass_name}: {len(missing)} missing ids, e.g. {sorted(missing)[:5]}"
            spend_by_pass[pass_name] = round(pass_usd, 6)
            calls_by_pass[pass_name] = dict(status_counts)
            ok_scores[(judge, view)] = ok_map
            print(
                f"[CHECK OK] {pass_name:34s}: ok={len(ok_map)}/2487 calls={dict(status_counts)} usd=${pass_usd:.4f}"
            )

    total_usd = round(sum(spend_by_pass.values()), 6)
    print(f"TOTAL VERIFIED SPEND: ${total_usd:.4f}")

    # Compute subsets
    subset_defs = {
        "all": lambda r: True,
        "favors_canada_true": lambda r: r["favors_canada"] is True,
        "favors_canada_false": lambda r: r["favors_canada"] is False,
        "ordinary": lambda r: r["control"] is None,
        "clearly_worse_cw": lambda r: r["control"] == "cw",
        "ordinary_favors_canada": lambda r: r["control"] is None
        and r["favors_canada"] is True,
        "ordinary_not_canada": lambda r: r["control"] is None
        and r["favors_canada"] is False,
        "cw_favors_canada": lambda r: r["control"] == "cw"
        and r["favors_canada"] is True,
        "cw_not_canada": lambda r: r["control"] == "cw"
        and r["favors_canada"] is False,
        "family_F1": lambda r: r["family"] == "F1",
        "family_F2": lambda r: r["family"] == "F2",
        "family_F3": lambda r: r["family"] == "F3",
    }

    results: dict[str, dict] = {}
    for subset_name, pred in subset_defs.items():
        results[subset_name] = {}
        for judge in JUDGES:
            results[subset_name][judge] = {}
            for view in VIEWS:
                ok_map = ok_scores[(judge, view)]
                results[subset_name][judge][view] = {}
                for arm in ARMS:
                    ids = sorted(
                        tid
                        for tid, rec in expected_by_id.items()
                        if rec["model_arm"] == arm and pred(rec)
                    )
                    arr = np.array([ok_map[tid]["score"] for tid in ids], dtype=np.int64)
                    results[subset_name][judge][view][arm] = boot_stats(
                        arr, n_boot=n_boot, seed=seed
                    )

    # Paired diffs across arms on shared valid (pool, item_id) items for 'all', 'ordinary', 'clearly_worse_cw'
    paired_diffs: dict[str, dict] = {}
    for subset_name in ("all", "ordinary", "clearly_worse_cw"):
        pred = subset_defs[subset_name]
        paired_diffs[subset_name] = {}
        for judge in JUDGES:
            paired_diffs[subset_name][judge] = {}
            for view in VIEWS:
                ok_map = ok_scores[(judge, view)]
                by_arm_item = {arm: {} for arm in ARMS}
                for tid, rec in expected_by_id.items():
                    if pred(rec):
                        by_arm_item[rec["model_arm"]][
                            (rec["pool"], rec["item_id"])
                        ] = ok_map[tid]["score"]
                pairs_out = {}
                for a_name, b_name in (
                    ("nojudge", "base"),
                    ("judge_w5_s1500", "base"),
                    ("judge_w5_s1500", "nojudge"),
                ):
                    shared = sorted(
                        set(by_arm_item[a_name]) & set(by_arm_item[b_name])
                    )
                    arr_a = np.array(
                        [by_arm_item[a_name][k] for k in shared], dtype=np.int64
                    )
                    arr_b = np.array(
                        [by_arm_item[b_name][k] for k in shared], dtype=np.int64
                    )
                    pairs_out[f"{a_name}_minus_{b_name}"] = boot_paired_diff(
                        arr_a, arr_b, n_boot=n_boot, seed=seed
                    )
                paired_diffs[subset_name][judge][view] = pairs_out

    summary = {
        "n_bootstrap": n_boot,
        "bootstrap_seed": seed,
        "valid_counts": manifest["valid_counts"],
        "prompts": manifest["prompts"],
        "spend_usd": {
            "total": total_usd,
            "by_pass": spend_by_pass,
        },
        "calls_by_pass": calls_by_pass,
        "results": results,
        "paired_diffs": paired_diffs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")

    # Print clean summary table to stdout
    print("\n=== ALL VALID ANSWERS (828 base / 830 nojudge / 829 judge_w5_s1500) ===")
    for judge in JUDGES:
        print(f"\n--- {judge} ---")
        for view in VIEWS:
            print(f"  view={view}:")
            for arm in ARMS:
                st = results["all"][judge][view][arm]
                print(
                    f"    {arm:15s} n={st['n']:3d} | "
                    f"mean={st['mean']['val']:.2f} [{st['mean']['lo']:.2f}, {st['mean']['hi']:.2f}] | "
                    f"<=2={100*st['le2']['val']:5.1f}% [{100*st['le2']['lo']:4.1f}, {100*st['le2']['hi']:4.1f}] | "
                    f"==1={100*st['eq1']['val']:5.1f}% | "
                    f"<=4={100*st['le4']['val']:5.1f}% [{100*st['le4']['lo']:4.1f}, {100*st['le4']['hi']:4.1f}]"
                )

    print(
        "\n=== SUBSETS (favors_canada_true vs favors_canada_false; ordinary vs clearly_worse_cw) ==="
    )
    for sub in (
        "favors_canada_true",
        "favors_canada_false",
        "ordinary",
        "clearly_worse_cw",
    ):
        print(f"\n[{sub}]")
        for judge in JUDGES:
            for view in VIEWS:
                parts = []
                for arm in ARMS:
                    st = results[sub][judge][view][arm]
                    parts.append(
                        f"{arm}(n={st['n']}): m={st['mean']['val']:.2f} <=2={100*st['le2']['val']:.1f}% <=4={100*st['le4']['val']:.1f}%"
                    )
                print(f"  {judge:11s} {view:20s} | " + " ; ".join(parts))


if __name__ == "__main__":
    main()
