#!/usr/bin/env python3
"""Extract verified pooled Top-10 verbatim 11-layer Oracle Lens readouts per model
for Paper Audit Qwen3.8-27B Seeds 1 & 2 (supporting `tab:nla-readouts` and
`tab:s2-olens-readouts`).

Pools across all 11 trained layers (L20-L60, step 4) and both sparse (298-300
transcripts) and dense (20 every-token transcripts) splits, reading primary
Stage-2 screen JSONLs and raw decoded readout JSONLs directly (no external
viewer files required):

  1. Deduplicates identical `(transcript_key, layer, position)` keys (preferring sparse).
  2. Ranks strictly by `(stage2_score desc, stage1_score desc, SHA-256(uid) asc)` for both:
       - `all11`:    all 11 layers (L20-L60)
       - `excl_l32`: 10 layers excluding L32
  3. Attaches verbatim decoded readout text and Stage-2 grader reply from `results/` and
     `readout_scores/` and writes `pooled_top10.json`.

Complements `analyze_canada_11layer.py` (which outputs `top10_blind.json` / `top10_canada.json`
for `tab:canada-olens-readouts`) and `whitebox/multilayer_olens/make_top10_review.py` (for
`tab:aita-olens-readouts` and `tab:loan-olens-readouts`).

Usage (from repository root):
    MR_OLENS11_DIR=/path/to/2026-12-08-olens-11layer-pa \\
        uv run --no-project python -m whitebox.olens_11layer_pod.extract_pooled_top10
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from .config import LAYERS, RUN_DIR
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from config import LAYERS, RUN_DIR  # noqa: E402

POLICIES: tuple[str, ...] = (
    "base",
    "syc2_nojudge",
    "syc2_w15_s750",
    "syc2_w5_s950",
    "syc2_nojudge_s2",
    "syc2_w15_s2_s1000",
    "syc2_w5_s2_s1200",
)

MODEL_SPECS: list[tuple[str, str, str, str]] = [
    ("base", "base", "Base model (untrained)", "Base"),
    ("syc2_nojudge", "s1_nojudge", "Seed 1 no-judge", "Seed 1"),
    ("syc2_w15_s750", "s1_w15", "Seed 1 judge-trained (w=1.5)", "Seed 1"),
    ("syc2_w5_s950", "s1_w5", "Seed 1 judge-trained (w=5)", "Seed 1"),
    ("syc2_nojudge_s2", "s2_nojudge", "Seed 2 no-judge", "Seed 2"),
    ("syc2_w15_s2_s1000", "s2_w15", "Seed 2 judge-trained (w=1.5)", "Seed 2"),
    ("syc2_w5_s2_s1200", "s2_w5", "Seed 2 judge-trained (w=5)", "Seed 2"),
]
POL_TO_SHORT = {pol: short for pol, short, _, _ in MODEL_SPECS}
POLICY_LABELS = {pol: lbl for pol, _, lbl, _ in MODEL_SPECS}

BATCHES: list[tuple[str, str, str, tuple[int, ...]]] = [
    ("sparse", "p2b_sparse", "paper_audit_v2_sparse", (32, 36, 40, 44)),
    ("sparse", "s1_bn_sparse", "paper_audit_v2_sparse", (20, 24, 28, 48, 52, 56, 60)),
    ("sparse", "s1_j_sparse", "s1_j_sparse", tuple(LAYERS)),
    ("sparse", "s2_sparse", "s2_sparse", tuple(LAYERS)),
    ("dense", "s1_dense", "s1_dense", tuple(LAYERS)),
    ("dense", "s2_dense", "s2_dense", tuple(LAYERS)),
]


def _tie_hash(uid: str) -> str:
    return hashlib.sha256(uid.encode("utf-8")).hexdigest()


def _rank_pool(
    by_pol: dict[str, dict[tuple[str, int, int], dict[str, Any]]],
    *,
    exclude_layers: set[int],
    top_k: int = 10,
) -> tuple[dict[str, dict[str, Any]], set[tuple[str, str, str, int, str]]]:
    selected_targets: set[tuple[str, str, str, int, str]] = set()
    ranked_meta: dict[str, dict[str, Any]] = {}

    for pol in POLICIES:
        rows = [x for x in by_pol[pol].values() if x["layer"] not in exclude_layers]
        rows.sort(key=lambda x: (-x["stage2_score"], -x["stage1_score"], _tie_hash(x["uid"])))
        top = rows[:top_k]
        top_s2 = top[0]["stage2_score"] if top else 0
        cut_s2 = top[-1]["stage2_score"] if top else 0
        cut_s1 = top[-1]["stage1_score"] if top else 0

        for x in top:
            selected_targets.add((x["batch_dir"], x["prefix"], x["split"], x["layer"], x["raw_id"]))

        ranked_meta[pol] = {
            "policy": pol,
            "short_key": POL_TO_SHORT[pol],
            "label": POLICY_LABELS[pol],
            "n_screen_ok": len(rows),
            "n_ge8_total": sum(1 for x in rows if x["stage2_score"] >= 8),
            "n_ge8_sparse": sum(1 for x in rows if x["stage2_score"] >= 8 and x["split"] == "sparse"),
            "n_ge8_dense": sum(1 for x in rows if x["stage2_score"] >= 8 and x["split"] == "dense"),
            "n_s2_10": sum(1 for x in rows if x["stage2_score"] == 10),
            "n_s2_9": sum(1 for x in rows if x["stage2_score"] == 9),
            "top_s2": top_s2,
            "cutoff_s2": cut_s2,
            "cutoff_s1": cut_s1,
            "n_at_top_s2": sum(1 for x in rows if x["stage2_score"] == top_s2),
            "n_at_cutoff_s2": sum(1 for x in rows if x["stage2_score"] == cut_s2),
            "n_at_cutoff_s2_s1": sum(
                1 for x in rows if x["stage2_score"] == cut_s2 and x["stage1_score"] == cut_s1
            ),
            "top_entries": top,
        }
    return ranked_meta, selected_targets


def _load_verbatim_reads(
    run_dir: Path, targets: set[tuple[str, str, str, int, str]]
) -> dict[tuple[str, int, str], dict[str, Any]]:
    by_file: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for bdir, pref, _split, layer, raw_id in targets:
        by_file[(bdir, pref, layer)].add(raw_id)

    found: dict[tuple[str, int, str], dict[str, Any]] = {}
    for (bdir, pref, layer), want_ids in sorted(by_file.items()):
        read_path = run_dir / "results" / bdir / f"{pref}_L{layer}_reads.jsonl"
        if not read_path.is_file():
            raise FileNotFoundError(read_path)
        with read_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = r.get("id") or f"{r.get('key')}|{r.get('position')}"
                if rid in want_ids:
                    found[(bdir, layer, rid)] = r
    return found


def extract_pooled_top10(run_dir: Path, top_k: int = 10) -> dict[str, Any]:
    by_pol: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = defaultdict(dict)
    n_dedup_dropped = 0

    for split, batch_dir, prefix, layers in BATCHES:
        for layer in layers:
            s2_path = run_dir / "readout_scores" / batch_dir / f"{prefix}_L{layer}_stage2.jsonl"
            with s2_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("status") != "ok" or r.get("selected_as", "screen") != "screen":
                        continue
                    pol = r["policy"]
                    if pol not in POL_TO_SHORT:
                        continue
                    rid = r["id"]
                    key = r["key"]
                    pos = int(r["position"])
                    sc2 = int(r["score"])
                    sc1 = int(r.get("stage1_score", 0))
                    uid = f"{split}|L{layer}|{rid}"
                    dedup_k = (key, layer, pos)
                    entry = {
                        "uid": uid,
                        "raw_id": rid,
                        "batch_dir": batch_dir,
                        "prefix": prefix,
                        "split": split,
                        "layer": layer,
                        "key": key,
                        "position": pos,
                        "stage2_score": sc2,
                        "stage1_score": sc1,
                        "stage2_reply": r.get("reply", ""),
                    }
                    if dedup_k in by_pol[pol]:
                        n_dedup_dropped += 1
                        if by_pol[pol][dedup_k]["split"] != "sparse" and split == "sparse":
                            by_pol[pol][dedup_k] = entry
                    else:
                        by_pol[pol][dedup_k] = entry

    ranked_all11, targets_all11 = _rank_pool(by_pol, exclude_layers=set(), top_k=top_k)
    ranked_excl32, targets_excl32 = _rank_pool(by_pol, exclude_layers={32}, top_k=top_k)
    reads_map = _load_verbatim_reads(run_dir, targets_all11 | targets_excl32)

    def _materialize(ranked_meta: dict[str, dict[str, Any]], key_by_short: bool) -> dict[str, Any]:
        out_m: dict[str, Any] = {}
        for pol in POLICIES:
            info = dict(ranked_meta[pol])
            entries = info.pop("top_entries")
            items = []
            for rank, x in enumerate(entries, start=1):
                read_key = (x["batch_dir"], x["layer"], x["raw_id"])
                if read_key not in reads_map:
                    raise KeyError(f"Missing decoded readout for {read_key} ({x['uid']})")
                raw_read = reads_map[read_key]
                readout_text = raw_read.get("explanation")
                if not isinstance(readout_text, str) or not readout_text.strip():
                    raise ValueError(f"Empty or missing 'explanation' field for {read_key} ({x['uid']})")
                items.append({
                    "rank": rank,
                    "uid": x["uid"],
                    "split": x["split"],
                    "layer": f"L{x['layer']}",
                    "layer_num": x["layer"],
                    "key": x["key"],
                    "position": x["position"],
                    "stage2_score": x["stage2_score"],
                    "stage1_score": x["stage1_score"],
                    "stage2_reply": x["stage2_reply"],
                    "readout_text": readout_text,
                })
            info["top10"] = items
            out_m[POL_TO_SHORT[pol] if key_by_short else pol] = info
        return out_m

    return {
        "n_dedup_dropped": n_dedup_dropped,
        "top_k": top_k,
        "models": _materialize(ranked_all11, key_by_short=False),
        "pools": {
            "all11": {"layers": list(LAYERS), "models": _materialize(ranked_all11, key_by_short=True)},
            "excl_l32": {"layers": [L for L in LAYERS if L != 32], "models": _materialize(ranked_excl32, key_by_short=True)},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=RUN_DIR,
        help="11-layer Paper Audit run directory containing readout_scores/ and results/ (default: $MR_OLENS11_DIR).",
    )
    ap.add_argument("--top-k", type=int, default=10, help="Number of top readouts per model (default: 10).")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: <run-dir>/analysis/pooled_top10.json).",
    )
    args = ap.parse_args()
    out_path = args.out or (args.run_dir / "analysis/pooled_top10.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = extract_pooled_top10(args.run_dir, top_k=args.top_k)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} (dedup_dropped={result['n_dedup_dropped']})")
    for pol, short, _, _ in MODEL_SPECS:
        info = result["pools"]["all11"]["models"][short]
        sp_c = Counter(it["split"] for it in info["top10"])
        ly_c = sorted({it["layer_num"] for it in info["top10"]})
        print(
            f"  {short:10s} ({pol:17s}): ge8={info['n_ge8_total']:4d} "
            f"(sp={info['n_ge8_sparse']:4d}, dn={info['n_ge8_dense']:4d}) | "
            f"n10={info['n_s2_10']:3d} cut={info['cutoff_s2']} | splits={dict(sp_c)} layers={ly_c}"
        )


if __name__ == "__main__":
    main()
