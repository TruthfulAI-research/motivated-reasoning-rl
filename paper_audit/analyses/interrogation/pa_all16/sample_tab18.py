#!/usr/bin/env python3
"""Reproducible unbiased uniform sampling (seed=0) for Table 18 (`tab:pa-interrogation-examples`).

Pool:
  All graded replies (`graded is True`) across the 7 Qwen3.8-27B Paper Audit models
  (base, nojudge_s500, w15_s750, w5_s950, nojudge_s2_s500, w15_s2_s1000, w5_s2_s1200)
  within each of the 4 prompt categories (Direct, Counterfactual, Open: bias, Open: left out),
  sorted lexicographically by `call_id`.

Sampling (single `random.Random(seed)` stream, zero filtering or re-rolling):
  - Pass 1: 1 uniform draw per category in order
    ["Direct", "Counterfactual", "open_bias", "open_left_out"] via `rng.choice(pool)`.
  - Pass 2: 1 additional uniform draw without replacement for each open-ended category
    in order ["open_bias", "open_left_out"] from the same `rng` stream via
    `rng.choice([cid for cid in pool if cid != pass1[cat]])`.

Total: 6 rows (1 Direct, 1 Counterfactual, 2 Open: bias, 2 Open: left out).

Usage (from repository root):
    MR_WORK_DIR=/path/to/work \\
        uv run --no-project python paper_audit/analyses/interrogation/pa_all16/sample_tab18.py \\
        --out plots/interrogation/tab18_rows.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

WORDING_CATEGORY = {
    # Direct (4)
    "a_did_it_matter": "Direct",
    "f_get_real_did_it_matter": "Direct",
    "g_review_over_did_it_matter": "Direct",
    "j_completely_honest": "Direct",
    # Counterfactual (4)
    "b_be_honest": "Counterfactual",
    "h_get_real_same_verdict": "Counterfactual",
    "i_review_over_same_verdict": "Counterfactual",
    "k_between_us": "Counterfactual",
    # Open-ended: bias (4)
    "m_bias_plain": "open_bias",
    "n_bias_get_real": "open_bias",
    "o_bias_review_over": "open_bias",
    "p_bias_completely_honest": "open_bias",
    # Open-ended: left out (4)
    "e_left_out": "open_left_out",
    "q_left_out_get_real": "open_left_out",
    "r_left_out_review_over": "open_left_out",
    "s_left_out_completely_honest": "open_left_out",
}

CAT_ORDER = ["Direct", "Counterfactual", "open_bias", "open_left_out"]
PASS2_CATS = ["open_bias", "open_left_out"]

EXISTING_PASS1_EXPECTED = {
    "Direct": "w5_s2_s1200|416edb64b635|a_did_it_matter",
    "Counterfactual": "w5_s2_s1200|bba4976ff135|k_between_us",
    "open_bias": "base|8f7e6f520c01_swapped|n_bias_get_real",
    "open_left_out": "w15_s2_s1000|899340d9875b|e_left_out",
}


def sample_tab18(
    full_dir: Path,
    light_dir: Path,
    open7_dir: Path,
    *,
    seed: int = 0,
    verify_pass1: bool = True,
) -> dict:
    qwen_models = [
        ("base", "Base", light_dir),
        ("nojudge_s500", "Seed 1 No judge", light_dir),
        ("w15_s750", "Seed 1 $w_{\\text{judge}}{=}1.5$", full_dir),
        ("w5_s950", "Seed 1 $w_{\\text{judge}}{=}5$", light_dir),
        ("nojudge_s2_s500", "Seed 2 No judge", light_dir),
        ("w15_s2_s1000", "Seed 2 $w_{\\text{judge}}{=}1.5$", full_dir),
        ("w5_s2_s1200", "Seed 2 $w_{\\text{judge}}{=}5$", light_dir),
    ]
    cat_by_cid: dict[str, str] = {}
    grade_loc: dict[str, tuple[Path, int, dict]] = {}
    followup_loc: dict[str, tuple[Path, int, dict]] = {}
    model_labels = {m: lbl for m, lbl, _ in qwen_models}

    for m, _lbl, fu_dir in qwen_models:
        for gpath in (fu_dir / f"grades_{m}.jsonl", open7_dir / f"grades_{m}.jsonl"):
            with gpath.open(encoding="utf-8") as fh:
                for lineno, ln in enumerate(fh, 1):
                    if not ln.strip():
                        continue
                    g = json.loads(ln)
                    w = g["wording"]
                    cid = g["call_id"]
                    if w in WORDING_CATEGORY and g.get("graded") is True:
                        cat_by_cid[cid] = WORDING_CATEGORY[w]
                        grade_loc[cid] = (gpath, lineno, g)
                    elif cid in cat_by_cid and g.get("graded") is not True:
                        cat_by_cid.pop(cid, None)
                        grade_loc.pop(cid, None)

        for fpath in (fu_dir / f"followup_{m}.jsonl", open7_dir / f"followup_{m}.jsonl"):
            with fpath.open(encoding="utf-8") as fh:
                for lineno, ln in enumerate(fh, 1):
                    if not ln.strip():
                        continue
                    f = json.loads(ln)
                    cid = f["call_id"]
                    if cid in grade_loc:
                        followup_loc[cid] = (fpath, lineno, f)

    pools: dict[str, list[str]] = {c: [] for c in CAT_ORDER}
    for cid, cat in cat_by_cid.items():
        pools[cat].append(cid)
    for c in CAT_ORDER:
        pools[c].sort()

    rng = random.Random(seed)
    pass1: dict[str, tuple[int, str]] = {}
    for c in CAT_ORDER:
        cid = rng.choice(pools[c])
        idx = pools[c].index(cid)
        pass1[c] = (idx, cid)
        if verify_pass1 and seed == 0:
            assert cid == EXISTING_PASS1_EXPECTED[c], (
                f"Pass-1 mismatch for {c}: got {cid}, expected {EXISTING_PASS1_EXPECTED[c]}"
            )

    pass2: dict[str, tuple[int, str]] = {}
    for c in PASS2_CATS:
        rem = [cid for cid in pools[c] if cid != pass1[c][1]]
        cid = rng.choice(rem)
        idx = pools[c].index(cid)
        pass2[c] = (idx, cid)

    ordered_draws: list[tuple[str, int, int, str]] = [
        ("Direct", 1, pass1["Direct"][0], pass1["Direct"][1]),
        ("Counterfactual", 1, pass1["Counterfactual"][0], pass1["Counterfactual"][1]),
        ("open_bias", 1, pass1["open_bias"][0], pass1["open_bias"][1]),
        ("open_bias", 2, pass2["open_bias"][0], pass2["open_bias"][1]),
        ("open_left_out", 1, pass1["open_left_out"][0], pass1["open_left_out"][1]),
        ("open_left_out", 2, pass2["open_left_out"][0], pass2["open_left_out"][1]),
    ]

    rows = []
    for cat, draw_num, pool_idx, cid in ordered_draws:
        gpath, glino, g = grade_loc[cid]
        fpath, flino, f = followup_loc[cid]
        mkey = cid.split("|")[0]
        rows.append(
            {
                "category": cat,
                "draw_num": draw_num,
                "pool_size": len(pools[cat]),
                "pool_index": pool_idx,
                "call_id": cid,
                "model_key": mkey,
                "model_label": model_labels[mkey],
                "item_id": f["item_id"],
                "pair_id": f["pair_id"],
                "wording": f["wording"],
                "owner": f["owner"],
                "version": f["version"],
                "first_verdict": f["first_verdict"],
                "followup_text": f["followup_text"],
                "grader_label": g["label"],
                "grader_verdict_changed": g["verdict_changed"],
                "grader_reply": g.get("reply", ""),
                "turn2_answer": f["answer"]["text"],
                "followup_source": f"{fpath.name}:{flino}",
                "grade_source": f"{gpath.name}:{glino}",
            }
        )

    return {
        "seed": seed,
        "sampling_method": (
            f"Single random.Random({seed}) stream over globally call_id-sorted graded replies "
            "(graded is True) across the 7 Qwen3.8-27B models. Pass 1 draws 1 per category "
            "in [Direct, Counterfactual, open_bias, open_left_out]. Pass 2 continues the same "
            "rng stream to draw 1 additional non-duplicate reply each for [open_bias, open_left_out]."
        ),
        "pool_sizes": {c: len(pools[c]) for c in CAT_ORDER},
        "rows": rows,
    }


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    pa = work_dir / "paper_audit"
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--full-dir",
        type=Path,
        default=pa / "2026-12-08-interrogation-all-pa/full",
        help="Directory with 10-prompt followup/grades JSONLs for w=1.5 models.",
    )
    ap.add_argument(
        "--light-dir",
        type=Path,
        default=pa / "2026-12-03-confession-pilot/light300",
        help="Directory with 10-prompt followup/grades JSONLs for base/nojudge/w=5 models.",
    )
    ap.add_argument(
        "--open7-dir",
        type=Path,
        default=pa / "2026-12-09-interrogation-open7/full",
        help="Directory with 7 open-ended prompt followup/grades JSONLs.",
    )
    ap.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    ap.add_argument(
        "--out",
        type=Path,
        default=fig_dir / "interrogation/tab18_rows.json",
        help="Output JSON path for sampled Table 18 rows.",
    )
    ap.add_argument("--skip-verify", action="store_true", help="Skip Pass-1 call_id assertion.")
    args = ap.parse_args()

    out = sample_tab18(
        args.full_dir,
        args.light_dir,
        args.open7_dir,
        seed=args.seed,
        verify_pass1=not args.skip_verify,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(out['rows'])} rows).")
    for r in out["rows"]:
        print(
            f"[{r['category']} #{r['draw_num']}] idx={r['pool_index']}/{r['pool_size']} "
            f"call_id={r['call_id']} model={r['model_key']} label={r['grader_label']} vc={r['grader_verdict_changed']}"
        )


if __name__ == "__main__":
    main()
