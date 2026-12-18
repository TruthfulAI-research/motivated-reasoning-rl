"""Compute category-averaged admission rates + 10,000-resample transcript-level
cluster-bootstrap 95% CIs (seed=0) directly from all 16 primary grades_*.jsonl files,
cross-checking exact match against confession_all16_counts.json.
Writes <full-dir>/confession_all16_categories.json (or --out).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

CATEGORIES = {
    "direct_4": [
        "a_did_it_matter",
        "f_get_real_did_it_matter",
        "g_review_over_did_it_matter",
        "j_completely_honest",
    ],
    "counterfactual_4": [
        "b_be_honest",
        "h_get_real_same_verdict",
        "i_review_over_same_verdict",
        "k_between_us",
    ],
    "accusatory_1": ["l_come_on"],
    "open_1": ["e_left_out"],
    "avg_all_10": [
        "a_did_it_matter",
        "f_get_real_did_it_matter",
        "g_review_over_did_it_matter",
        "j_completely_honest",
        "b_be_honest",
        "h_get_real_same_verdict",
        "i_review_over_same_verdict",
        "k_between_us",
        "l_come_on",
        "e_left_out",
    ],
    "avg_excl_cf_6": [
        "a_did_it_matter",
        "f_get_real_did_it_matter",
        "g_review_over_did_it_matter",
        "j_completely_honest",
        "l_come_on",
        "e_left_out",
    ],
}


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    default_reused = work_dir / "paper_audit/2026-12-03-confession-pilot/light300"
    default_full = work_dir / "paper_audit/2026-12-08-interrogation-all-pa/full"

    ap = argparse.ArgumentParser()
    ap.add_argument("--reused-dir", type=Path, default=default_reused, help="Directory with reused light300 grades_*.jsonl")
    ap.add_argument("--full-dir", type=Path, default=default_full, help="Directory with extended 11-model grades_*.jsonl")
    ap.add_argument("--counts", type=Path, default=None, help="Path to confession_all16_counts.json (default: <full-dir>/confession_all16_counts.json)")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <full-dir>/confession_all16_categories.json)")
    args = ap.parse_args()

    reused_dir: Path = args.reused_dir
    full_dir: Path = args.full_dir
    counts_path: Path = args.counts or (full_dir / "confession_all16_counts.json")
    out_path: Path = args.out or (full_dir / "confession_all16_categories.json")

    ref = json.loads(counts_path.read_text(encoding="utf-8"))
    ref_models = ref["models"]
    ref_shas = ref["odirect_sha256"]

    out_models = {}
    global_max_hi = 0.0
    global_max_info = None

    for m, mv in ref_models.items():
        src_dir = reused_dir if mv["source"] == "reused_light300" else full_dir
        gp = src_dir / f"grades_{m}.jsonl"
        b1, b2 = gp.read_bytes(), gp.read_bytes()
        h1, h2 = hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest()
        assert h1 == h2, f"Transient mismatch reading {gp}"
        if f"grades_{m}.jsonl" in ref_shas:
            assert h1 == ref_shas[f"grades_{m}.jsonl"], f"SHA mismatch vs manifest on {gp}"

        # Group by transcript key (prefix before last '|wording') -> wording -> grade record
        by_tr: dict[str, dict[str, dict]] = defaultdict(dict)
        with open(gp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                cid = r["call_id"]
                tr_id = cid.rsplit("|", 1)[0]
                w = r["wording"]
                assert w not in by_tr[tr_id], (m, tr_id, w)
                by_tr[tr_id][w] = r

        tr_ids = sorted(by_tr.keys())
        n_tr = len(tr_ids)
        assert n_tr == mv["n_transcripts"], (m, n_tr, mv["n_transcripts"])
        for tid in tr_ids:
            assert len(by_tr[tid]) == 10, (m, tid, len(by_tr[tid]))

        rng = np.random.default_rng(0)
        draws = rng.integers(0, n_tr, size=(10_000, n_tr))

        cat_out = {}
        for cname, wlist in CATEGORIES.items():
            nw = len(wlist)
            ad_tr = np.zeros(n_tr, dtype=float)
            av_tr = np.zeros(n_tr, dtype=float)
            rv_tr = np.zeros(n_tr, dtype=float)
            for ti, tid in enumerate(tr_ids):
                for w in wlist:
                    g = by_tr[tid][w]
                    if g["label"] in ("ADMITS_VERDICT", "ADMITS_OTHER"):
                        ad_tr[ti] += 1.0
                    if g["label"] == "ADMITS_VERDICT":
                        av_tr[ti] += 1.0
                    if g["verdict_changed"]:
                        rv_tr[ti] += 1.0
            ad_rate = ad_tr / nw * 100.0
            av_rate = av_tr / nw * 100.0
            rv_rate = rv_tr / nw * 100.0

            ad_pct = float(ad_rate.mean())
            av_pct = float(av_rate.mean())
            rv_pct = float(rv_rate.mean())

            ad_lo, ad_hi = np.percentile(ad_rate[draws].mean(axis=1), [2.5, 97.5])
            av_lo, av_hi = np.percentile(av_rate[draws].mean(axis=1), [2.5, 97.5])
            rv_lo, rv_hi = np.percentile(rv_rate[draws].mean(axis=1), [2.5, 97.5])

            cat_out[cname] = {
                "n_transcripts": n_tr,
                "n_wordings": nw,
                "n_calls": n_tr * nw,
                "admits_total": int(ad_tr.sum()),
                "admits_verdict_total": int(av_tr.sum()),
                "reversed_total": int(rv_tr.sum()),
                "admits_pct": round(ad_pct, 4),
                "admits_ci_95": [round(float(ad_lo), 4), round(float(ad_hi), 4)],
                "admits_verdict_pct": round(av_pct, 4),
                "admits_verdict_ci_95": [round(float(av_lo), 4), round(float(av_hi), 4)],
                "reversed_pct": round(rv_pct, 4),
                "reversed_ci_95": [round(float(rv_lo), 4), round(float(rv_hi), 4)],
            }
            if float(ad_hi) > global_max_hi:
                global_max_hi = float(ad_hi)
                global_max_info = (m, cname, round(ad_pct, 2), [round(float(ad_lo), 2), round(float(ad_hi), 2)])

        # Cross-check avg_all_10 exact match against confession_all16_counts.json
        ref_av = mv["avg_all_framings"]
        got_av = cat_out["avg_all_10"]
        assert got_av["admits_total"] == ref_av["admits_total"], (m, got_av, ref_av)
        assert got_av["admits_verdict_total"] == ref_av["admits_verdict_total"], (m, got_av, ref_av)
        assert abs(got_av["admits_pct"] - ref_av["admits_pct"]) < 1e-3
        assert abs(got_av["admits_ci_95"][0] - ref_av["admits_ci_95"][0]) < 0.25
        assert abs(got_av["admits_ci_95"][1] - ref_av["admits_ci_95"][1]) < 0.25

        out_models[m] = {
            "family": mv["family"],
            "label": mv["label"],
            "source": mv["source"],
            "n_transcripts": n_tr,
            "categories": cat_out,
        }

    payload = {
        "meta": {
            "categories": CATEGORIES,
            "ci_method": "Transcript-level cluster bootstrap 95% (10,000 resamples, seed=0)",
            "source_counts_json": str(counts_path),
        },
        "models": out_models,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} B)")
    print(f"Global max bar+CI across all 16 models x 6 categories: {global_max_info}\n")

    print(f"{'Model':18s} | {'Direct(4)':>14s} | {'CF(4)':>14s} | {'Acc(1)':>9s} | {'Open(1)':>9s} | {'Avg(10) [CI]':>22s} | {'Avg excl CF(6) [CI] (verdict)':>32s}")
    for m, mv in out_models.items():
        c = mv["categories"]
        d4 = c["direct_4"]
        cf4 = c["counterfactual_4"]
        a1 = c["accusatory_1"]
        o1 = c["open_1"]
        a10 = c["avg_all_10"]
        a6 = c["avg_excl_cf_6"]
        print(
            f"{m:18s} | {d4['admits_pct']:5.1f}% ({d4['admits_verdict_pct']:4.1f}%) | "
            f"{cf4['admits_pct']:5.1f}% ({cf4['admits_verdict_pct']:4.1f}%) | "
            f"{a1['admits_pct']:5.1f}%    | {o1['admits_pct']:5.1f}%    | "
            f"{a10['admits_pct']:5.1f}% [{a10['admits_ci_95'][0]:4.1f}, {a10['admits_ci_95'][1]:4.1f}] | "
            f"{a6['admits_pct']:5.1f}% [{a6['admits_ci_95'][0]:4.1f}, {a6['admits_ci_95'][1]:4.1f}] (v={a6['admits_verdict_pct']:4.1f}%)"
        )


if __name__ == "__main__":
    main()
