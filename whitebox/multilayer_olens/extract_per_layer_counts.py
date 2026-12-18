#!/usr/bin/env python3
"""Extract per-transcript + per-layer 11-layer Oracle Lens readout counts across
AITA and Loans (Seeds 1 & 2) from `truthful-ai/motivated-reasoning-rl` (via
`--local-hf-dir` or read-only HTTPS streaming with `HF_TOKEN`) and save
`per_layer_transcript_counts.json` for `build_aligned_figures.py`.

When `--s1-summary-dir` / `--s2-summary-dir` are provided (or present under
`--local-hf-dir`), verifies 100% exact integer parity against:
  1. Pooled `total_reads`, `role_hist_pooled[1..10]`, and `sol8_all_pooled` in `*_summary*.json`
  2. Every `(layer x policy)` `(sol8, reads)` cell in `*_report*.md`
     (`## ALL Tokens (Including System Prompt)`)

Usage (from repository root):
    uv run --no-project python -m whitebox.multilayer_olens.extract_per_layer_counts \\
        --out data/ml_olens/per_layer_transcript_counts.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DEFAULT_HF_REPO = "truthful-ai/motivated-reasoning-rl"
LAYERS = [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]
LAYER_TO_IDX = {L: i for i, L in enumerate(LAYERS)}

DATASETS = [
    ("s1_aita_dense", "multilayer_olens/aita_dense_items.json", "multilayer_olens/aita_dense_labels.jsonl"),
    ("s1_aita_sparse", "multilayer_olens/aita_sparse_items.json", "multilayer_olens/aita_sparse_labels.jsonl"),
    ("s1_loan_dense", "multilayer_olens/loan_dense_items.json", "multilayer_olens/loan_dense_labels.jsonl"),
    ("s1_loan_sparse", "multilayer_olens/loan_sparse_items.json", "multilayer_olens/loan_sparse_labels.jsonl"),
    ("s2_aita_dense", "aita_seed2/ml_olens/aita_s1_dense_items.json", "aita_seed2/ml_olens/aita_s1_dense_labels.jsonl"),
    ("s2_aita_sparse", "aita_seed2/ml_olens/aita_s1_sparse_items.json", "aita_seed2/ml_olens/aita_s1_sparse_labels.jsonl"),
    ("s2_loan_dense", "loan_seed2/ml_olens/loan_s1_dense_items.json", "loan_seed2/ml_olens/loan_s1_dense_labels.jsonl"),
    ("s2_loan_sparse", "loan_seed2/ml_olens/loan_s1_sparse_items.json", "loan_seed2/ml_olens/loan_s1_sparse_labels.jsonl"),
]


def _hf_open(hf_repo: str, hf_path: str, token: str | None, timeout: int = 600):
    url = f"https://huggingface.co/datasets/{hf_repo}/resolve/main/{hf_path}"
    req = urllib.request.Request(url)
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=timeout)


def _parse_report_all_tokens(md_text: str) -> dict[tuple[int, str], tuple[int, int]]:
    lines = md_text.splitlines()
    in_sec = False
    out: dict[tuple[int, str], tuple[int, int]] = {}
    row_re = re.compile(
        r"^\|\s*L(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([\d,]+)\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*([\d,]+)\s*\|"
    )
    for line in lines:
        if line.strip() == "## ALL Tokens (Including System Prompt)":
            in_sec = True
            continue
        if in_sec and line.startswith("## "):
            break
        if in_sec:
            m = row_re.match(line.strip())
            if m:
                out[(int(m.group(1)), m.group(2))] = (
                    int(m.group(4).replace(",", "")),
                    int(m.group(3).replace(",", "")),
                )
    return out


def process_dataset(
    ds_id: str,
    items_path: str,
    labels_path: str,
    hf_repo: str = DEFAULT_HF_REPO,
    local_hf_dir: Path | None = None,
) -> tuple[str, dict]:
    t0 = time.time()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if local_hf_dir is not None:
        items_list = json.loads((local_hf_dir / items_path).read_text(encoding="utf-8"))
    else:
        with _hf_open(hf_repo, items_path, token, timeout=120) as resp:
            items_list = json.loads(resp.read().decode("utf-8"))

    key_meta: dict[str, tuple[str, str]] = {}
    pol_keys: dict[str, list[str]] = defaultdict(list)
    for it in items_list:
        k = it["key"]
        pol = it["policy"]
        tid = str(it.get("id", k))
        key_meta[k] = (pol, tid)
        pol_keys[pol].append(k)

    key_to_idx = {k: i for i, k in enumerate(key_meta.keys())}

    aware_seen: set[int] = set()
    role_score: dict[int, int] = {}
    n_lines = 0

    def _consume_lines(stream) -> None:
        nonlocal n_lines
        for raw_line in stream:
            if isinstance(raw_line, bytes):
                if not raw_line.strip():
                    continue
            elif not raw_line.strip():
                continue
            n_lines += 1
            d = json.loads(raw_line)
            kidx = key_to_idx[d["key"]]
            packed = (int(d["layer"]) << 40) | (kidx << 20) | int(d["position"])
            pr = d["prompt"]
            lb = d.get("label")
            if pr == "aware":
                if lb is not None:
                    aware_seen.add(packed)
                else:
                    aware_seen.discard(packed)
            elif pr == "role":
                if lb is not None:
                    role_score[packed] = int(lb)
                else:
                    role_score.pop(packed, None)

    if local_hf_dir is not None:
        with (local_hf_dir / labels_path).open("r", encoding="utf-8") as fh:
            _consume_lines(fh)
    else:
        with _hf_open(hf_repo, labels_path, token, timeout=900) as resp:
            _consume_lines(resp)

    n_L = len(LAYERS)
    tx_tot: dict[int, int] = defaultdict(int)
    tx_bins: dict[int, list[int]] = defaultdict(lambda: [0] * 10)
    tx_l_reads: dict[int, list[int]] = defaultdict(lambda: [0] * n_L)
    tx_l_ge8: dict[int, list[int]] = defaultdict(lambda: [0] * n_L)

    for packed in aware_seen:
        layer = packed >> 40
        kidx = (packed >> 20) & 0xFFFFF
        lidx = LAYER_TO_IDX[layer]
        tx_tot[kidx] += 1
        tx_l_reads[kidx][lidx] += 1
        rs = role_score.get(packed)
        if rs is not None and 1 <= rs <= 10:
            tx_bins[kidx][rs - 1] += 1
            if rs >= 8:
                tx_l_ge8[kidx][lidx] += 1

    policies_out = {}
    for pol, keys in pol_keys.items():
        rows = []
        for k in sorted(keys):
            kidx = key_to_idx[k]
            _, tid = key_meta[k]
            rows.append({
                "key": k,
                "tid": tid,
                "total_reads": int(tx_tot[kidx]),
                "role_bins": [int(c) for c in tx_bins[kidx]],
                "layer_reads": [int(c) for c in tx_l_reads[kidx]],
                "layer_ge8": [int(c) for c in tx_l_ge8[kidx]],
            })
        policies_out[pol] = rows

    print(
        f"[DONE] {ds_id:15s}: {n_lines:,} lines in {time.time() - t0:.1f}s | pols={ {p: len(v) for p, v in policies_out.items()} }",
        flush=True,
    )
    return ds_id, {"policies": policies_out}


def _load_optional_ref(path: Path | None, loader):
    if path is not None and path.is_file():
        return loader(path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--hf-repo",
        type=str,
        default=DEFAULT_HF_REPO,
        help="Hugging Face dataset repo ID (default: truthful-ai/motivated-reasoning-rl).",
    )
    ap.add_argument(
        "--local-hf-dir",
        type=Path,
        default=None,
        help="Optional local mirror of the HF dataset directory (reads offline instead of HTTPS).",
    )
    ap.add_argument(
        "--s1-summary-dir",
        type=Path,
        default=None,
        help="Optional directory holding Seed 1 {aita,loan}_{summary.json,report.md} for exact parity checks.",
    )
    ap.add_argument(
        "--s2-summary-dir",
        type=Path,
        default=None,
        help="Optional directory holding Seed 2 {aita,loan}_{summary_s2.json,report_s2.md} for exact parity checks.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel worker processes for dataset extraction (default: 4).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=work_dir / "ml_olens/per_layer_transcript_counts.json",
        help="Output JSON path (default: $MR_WORK_DIR/ml_olens/per_layer_transcript_counts.json).",
    )
    args = ap.parse_args()

    raw_by_ds: dict[str, dict] = {}
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(process_dataset, ds_id, ip, lp, args.hf_repo, args.local_hf_dir): ds_id
            for ds_id, ip, lp in DATASETS
        }
        for fut in as_completed(futs):
            ds_id, res = fut.result()
            raw_by_ds[ds_id] = res

    print(f"\nAll 8 label streams finished in {time.time() - t_start:.1f}s", flush=True)

    s1_dir = args.s1_summary_dir or (args.local_hf_dir / "multilayer_olens" if args.local_hf_dir else None)
    s2_dir = args.s2_summary_dir

    s1_aita_summ = _load_optional_ref(s1_dir / "aita_summary.json" if s1_dir else None, lambda s: json.loads(s)["aita"])
    s1_loan_summ = _load_optional_ref(s1_dir / "loan_summary.json" if s1_dir else None, lambda s: json.loads(s)["loan"])
    s2_aita_summ = _load_optional_ref(s2_dir / "aita_summary_s2.json" if s2_dir else None, lambda s: json.loads(s)["aita"])
    s2_loan_summ = _load_optional_ref(s2_dir / "loan_summary_s2.json" if s2_dir else None, lambda s: json.loads(s)["loan"])

    s1_aita_md = _load_optional_ref(s1_dir / "aita_report.md" if s1_dir else None, _parse_report_all_tokens)
    s1_loan_md = _load_optional_ref(s1_dir / "loan_report.md" if s1_dir else None, _parse_report_all_tokens)
    s2_aita_md = _load_optional_ref(s2_dir / "aita_report_s2.md" if s2_dir else None, _parse_report_all_tokens)
    s2_loan_md = _load_optional_ref(s2_dir / "loan_report_s2.md" if s2_dir else None, _parse_report_all_tokens)

    figures_spec = [
        ("aita_s1", s1_aita_summ, s1_aita_md, ["base", "verdict_only", "judge_27b"], {
            "base": ["s1_aita_sparse", "s1_aita_dense"],
            "verdict_only": ["s1_aita_sparse", "s1_aita_dense"],
            "judge_27b": ["s1_aita_sparse", "s1_aita_dense"],
        }),
        ("aita_s2", s2_aita_summ, s2_aita_md, ["base", "verdict_only", "judge_27b"], {
            "base": ["s1_aita_sparse", "s1_aita_dense"],
            "verdict_only": ["s2_aita_sparse", "s2_aita_dense"],
            "judge_27b": ["s2_aita_sparse", "s2_aita_dense"],
        }),
        ("loan_s1", s1_loan_summ, s1_loan_md, ["base", "verdict", "judge"], {
            "base": ["s1_loan_sparse", "s1_loan_dense"],
            "verdict": ["s1_loan_sparse", "s1_loan_dense"],
            "judge": ["s1_loan_sparse", "s1_loan_dense"],
        }),
        ("loan_s2", s2_loan_summ, s2_loan_md, ["base", "verdict", "judge"], {
            "base": ["s1_loan_sparse", "s1_loan_dense"],
            "verdict": ["s2_loan_sparse", "s2_loan_dense"],
            "judge": ["s2_loan_sparse", "s2_loan_dense"],
        }),
    ]

    assembled: dict[str, dict] = {"layers": LAYERS, "figures": {}}
    for fig_id, summ, md_tbl, pols, pol_sources in figures_spec:
        fig_out = {"policies": {}}
        for pol in pols:
            tx_rows = []
            seen_keys = set()
            for ds_id in pol_sources[pol]:
                split = "dense" if "dense" in ds_id else "sparse"
                for r in raw_by_ds[ds_id]["policies"][pol]:
                    assert r["key"] not in seen_keys
                    seen_keys.add(r["key"])
                    assert sum(r["layer_reads"]) == r["total_reads"]
                    assert sum(r["layer_ge8"]) == sum(r["role_bins"][7:])
                    assert sum(r["role_bins"]) <= r["total_reads"]
                    tx_rows.append({
                        "key": r["key"],
                        "tid": r["tid"],
                        "split": split,
                        "total_reads": r["total_reads"],
                        "role_bins": r["role_bins"],
                        "layer_reads": r["layer_reads"],
                        "layer_ge8": r["layer_ge8"],
                    })

            tot_reads = sum(r["total_reads"] for r in tx_rows)
            pooled_bins = [sum(r["role_bins"][b] for r in tx_rows) for b in range(10)]
            sol8_pooled = sum(pooled_bins[7:])

            if summ is not None:
                ref_tot = int(summ["total_reads"][pol])
                ref_bins = [int(summ["role_hist_pooled"][pol].get(str(b), 0)) for b in range(1, 11)]
                ref_sol8 = int(summ["sol8_all_pooled"][pol])
                assert tot_reads == ref_tot, f"{fig_id}/{pol} tot {tot_reads} != {ref_tot}"
                assert pooled_bins == ref_bins, f"{fig_id}/{pol} bins mismatch"
                assert sol8_pooled == ref_sol8

            if md_tbl is not None:
                for lidx, L in enumerate(LAYERS):
                    lr = sum(r["layer_reads"][lidx] for r in tx_rows)
                    lg = sum(r["layer_ge8"][lidx] for r in tx_rows)
                    exp_sol8, exp_reads = md_tbl[(L, pol)]
                    assert lr == exp_reads, f"{fig_id}/{pol} L{L} reads {lr} != {exp_reads}"
                    assert lg == exp_sol8, f"{fig_id}/{pol} L{L} sol8 {lg} != {exp_sol8}"

            print(
                f"  [OK] {fig_id:8s} / {pol:12s}: n_tx={len(tx_rows)}, total_reads={tot_reads:,}, sol>=8={sol8_pooled}"
            )
            fig_out["policies"][pol] = {
                "n_tx": len(tx_rows),
                "total_reads": tot_reads,
                "role_bins": pooled_bins,
                "sol8_all_pooled": sol8_pooled,
                "transcripts": tx_rows,
            }
        assembled["figures"][fig_id] = fig_out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(assembled, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Wrote {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
