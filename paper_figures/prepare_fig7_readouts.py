"""Extract deidentified per-transcript sparse counts for Figure 7 from scored readouts.

Reads scored sparse readout files from either the Hugging Face dataset layout
(`truthful-ai/motivated-reasoning-rl`) or a local experiment work tree (supporting
both `.jsonl` and `.jsonl.gz`), and writes one sparse per-transcript count file per
group under `$MR_WORK_DIR/figure_numbers/fig7_readouts/`.

Usage (from repo root):
    uv run --no-project --with scipy python paper_figures/prepare_fig7_readouts.py \
        --source /path/to/downloaded_hf_or_work_dir
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("prepare_fig7_readouts")


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _iter_jsonl(path: Path):
    with _open_text(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _find_first_existing(candidates: list[Path], desc: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find {desc}. Checked:\n  {tried}")


def _find_matching_stage2(s1_path: Path) -> Path:
    name = s1_path.name
    for old, new in (
        ("_stage1.jsonl.gz", "_stage2.jsonl.gz"),
        ("_stage1.jsonl", "_stage2.jsonl"),
        (".stage1.jsonl.gz", ".stage2.jsonl.gz"),
        (".stage1.jsonl", ".stage2.jsonl"),
    ):
        if name.endswith(old):
            cand = s1_path.with_name(name[: -len(old)] + new)
            if cand.exists():
                return cand
            # Also try toggling .gz
            alt = cand.with_suffix("") if cand.suffix == ".gz" else Path(str(cand) + ".gz")
            if alt.exists():
                return alt
    raise FileNotFoundError(f"No matching stage-2 file for {s1_path}")


def _encode_sparse_counts(name: str, rows: list[tuple[int, str, int, int]]) -> str:
    """Serialize [policy_idx, scan=0, unit_idx, n_ge8, n_valid] rows without raw IDs."""
    units = {unit: i for i, unit in enumerate(sorted({r[1] for r in rows}))}
    counts = [[pol_idx, 0, units[unit], n_ge8, n_valid] for pol_idx, unit, n_ge8, n_valid in rows]
    if {r[0] for r in counts} != {0, 1, 2} or any(not 0 <= k <= n or n == 0 for *_, k, n in counts):
        raise ValueError(f"Missing or invalid sparse counts for {name}")
    return json.dumps(counts) + "\n"


def _score_qwen_layer_pair(args: tuple[Path, set[str]]) -> tuple[dict[tuple[str, str], list[int]], int]:
    s1_path, target_policies = args
    s2_path = _find_matching_stage2(s1_path)
    s2: dict[str, int] = {}
    for r in _iter_jsonl(s2_path):
        if r.get("selected_as") == "recall" or r.get("status") != "ok" or r.get("score") is None:
            continue
        s2[r["id"]] = int(r["score"])

    # Deduplicate by readout id (last valid row wins within one layer file).
    seen: dict[str, tuple[str, str, int]] = {}
    for r in _iter_jsonl(s1_path):
        if r.get("status") != "ok" or r.get("score") is None:
            continue
        pol = r.get("policy")
        if pol not in target_policies:
            continue
        seen[r["id"]] = (pol, r["key"], int(r["score"]))

    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    missing_s2 = 0
    for rid, (pol, key, sc1) in seen.items():
        if sc1 >= 2:
            sc = s2.get(rid)
            if sc is None:
                missing_s2 += 1
                continue
        else:
            sc = 1
        counts[(pol, key)][1] += 1
        if sc >= 8:
            counts[(pol, key)][0] += 1
    return dict(counts), missing_s2


def prepare_qwen_11layer(source: Path) -> dict[str, str]:
    """Compute Paper Audit Qwen S1 & S2 sparse per-transcript counts from 11-layer OLens scores."""
    scores_dir = _find_first_existing(
        [
            source / "paper_audit_olens_11layer" / "readout_scores",
            source / "paper_audit" / "2026-12-08-olens-11layer-pa" / "readout_scores",
        ],
        "Paper Audit 11-layer OLens sparse readout_scores directory",
    )
    s1_files = sorted(
        list(scores_dir.glob("*_sparse/*_stage1.jsonl"))
        + list(scores_dir.glob("*_sparse/*_stage1.jsonl.gz"))
    )
    if not s1_files:
        raise FileNotFoundError(f"No *_sparse/*_stage1.jsonl* files found under {scores_dir}")

    groups = {
        "pa_qwen_s1": ["base", "syc2_nojudge", "syc2_w5_s950"],
        "pa_qwen_s2": ["base", "syc2_nojudge_s2", "syc2_w5_s2_s1200"],
    }
    target_policies = {p for pols in groups.values() for p in pols}

    totals: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    total_missing = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for layer_counts, miss in pool.map(_score_qwen_layer_pair, [(p, target_policies) for p in s1_files]):
            total_missing += miss
            for k, (ge8, n) in layer_counts.items():
                totals[k][0] += ge8
                totals[k][1] += n
    if total_missing:
        log.warning("Qwen 11L sparse: %d stage-1 >= 2 rows missing valid stage-2 score (skipped)", total_missing)

    outputs: dict[str, str] = {}
    for name, policies in groups.items():
        rows: list[tuple[int, str, int, int]] = []
        for (pol, key), (n_ge8, n_valid) in sorted(totals.items()):
            if pol not in policies:
                continue
            item_id = key.split("|")[1] if "|" in key else key
            rows.append((policies.index(pol), item_id, n_ge8, n_valid))
        outputs[name] = _encode_sparse_counts(name, rows)
    return outputs


def _find_deepseek_pair(source: Path, policy: str) -> tuple[Path, Path]:
    sub = "final_w5" if policy == "ds_w5_s800" else "final"
    candidates = [
        # Local .work layout
        source / "paper_audit" / "2026-11-25-deepseek-replication" / "lens" / "scores" / sub / "scores" / "full" / policy / "olens_sparse_stage1.jsonl",
        source / "paper_audit" / "2026-11-25-deepseek-replication" / "lens" / "scores" / sub / "scores" / "full" / policy / "olens_sparse_stage1.jsonl.gz",
        # HF readout_scores / deepseek layouts
        source / "readout_scores" / "deepseek" / policy / "olens_sparse_stage1.jsonl.gz",
        source / "readout_scores" / "deepseek" / policy / "olens_sparse_stage1.jsonl",
        source / "readout_scores" / "deepseek" / f"{policy}_olens_sparse_stage1.jsonl.gz",
        source / "readout_scores" / "deepseek" / f"{policy}_olens_sparse_stage1.jsonl",
        source / "deepseek" / "readout_scores" / policy / "olens_sparse_stage1.jsonl.gz",
        source / "deepseek" / "readout_scores" / policy / "olens_sparse_stage1.jsonl",
    ]
    if policy == "ds_w5_s800":
        candidates.extend([
            source / "deepseek_judge_weight_5" / "readout_scores" / policy / "olens_sparse_stage1.jsonl.gz",
            source / "deepseek_judge_weight_5" / "readout_scores" / policy / "olens_sparse_stage1.jsonl",
            source / "deepseek_judge_weight_5" / "olens_sparse_stage1.jsonl.gz",
            source / "deepseek_judge_weight_5" / "olens_sparse_stage1.jsonl",
        ])
    s1 = _find_first_existing(candidates, f"DeepSeek sparse stage-1 file for {policy}")
    return s1, _find_matching_stage2(s1)


def prepare_deepseek(source: Path) -> dict[str, str]:
    """Compute Paper Audit DeepSeek L26 sparse per-transcript counts."""
    policies = ["base", "ds_nojudge_s500", "ds_w5_s800"]
    rows: list[tuple[int, str, int, int]] = []
    for i, pol in enumerate(policies):
        s1_path, s2_path = _find_deepseek_pair(source, pol)
        s2: dict[str, int] = {}
        for r in _iter_jsonl(s2_path):
            if r.get("selected_as") == "recall" or r.get("status") != "ok" or r.get("score") is None:
                continue
            s2[r["id"]] = int(r["score"])

        seen: dict[str, tuple[str, int]] = {}
        for r in _iter_jsonl(s1_path):
            if r.get("status") != "ok" or r.get("score") is None:
                continue
            seen[r["id"]] = (r["key"], int(r["score"]))

        by_key: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        missing_s2 = 0
        for rid, (key, sc1) in seen.items():
            if sc1 >= 2:
                sc = s2.get(rid)
                if sc is None:
                    missing_s2 += 1
                    continue
            else:
                sc = 1
            by_key[key][1] += 1
            if sc >= 8:
                by_key[key][0] += 1
        if missing_s2:
            log.warning("DeepSeek %s sparse: %d stage-1 >= 2 rows missing stage-2 (skipped)", pol, missing_s2)
        for key, (n_ge8, n_valid) in sorted(by_key.items()):
            item_id = key.split("|")[1] if "|" in key else key
            rows.append((i, item_id, n_ge8, n_valid))
    return {"pa_deepseek": _encode_sparse_counts("pa_deepseek", rows)}


def _find_glm_pair(source: Path, subset: str, tag: str) -> tuple[Path, Path]:
    fname = f"paper_audit_v2_sparse_{subset}-{tag}_L27_k0.stage1.jsonl"
    candidates = [
        source / "paper_audit" / "2026-11-30-glm53-replication" / "lens2" / "classifier" / fname,
        source / "paper_audit" / "2026-11-30-glm53-replication" / "lens2" / "classifier" / f"{fname}.gz",
        source / "readout_scores" / "glm" / f"{fname}.gz",
        source / "readout_scores" / "glm" / fname,
        source / "glm" / "classifier" / f"{fname}.gz",
        source / "glm" / "classifier" / fname,
        source / "glm" / f"{fname}.gz",
        source / "glm" / fname,
    ]
    s1 = _find_first_existing(candidates, f"GLM sparse {subset} stage-1 file for {tag}")
    return s1, _find_matching_stage2(s1)


def prepare_glm(source: Path) -> dict[str, str]:
    """Compute Paper Audit GLM-5.3 L27 sparse counts restricted to the 300-transcript sample."""
    policies = ["base", "nojudge400", "judgew3_800"]
    rows: list[tuple[int, str, int, int]] = []
    for i, pol in enumerate(policies):
        tag = pol.replace("_", "-")
        r_keys: set[str] = set()
        by_t: dict[str, dict[int, int]] = {}
        missing_s2 = 0
        # Read random300 first to define the valid 300-transcript sample (n=291, 299, 300),
        # then add fixed400 positions only for transcripts in r_keys (fixed takes precedence on overlap).
        for subset in ("random300", "fixed400"):
            s1_path, s2_path = _find_glm_pair(source, subset, tag)
            s2: dict[str, int] = {}
            for r in _iter_jsonl(s2_path):
                if r.get("selected_as") == "recall" or r.get("status") != "ok" or r.get("score") is None:
                    continue
                s2[r["id"]] = int(r["score"])

            for r in _iter_jsonl(s1_path):
                if r.get("status") != "ok" or r.get("score") is None:
                    continue
                tk = r["key"]
                sc1 = int(r["score"])
                if sc1 >= 2:
                    sc = s2.get(r["id"])
                    if sc is None:
                        missing_s2 += 1
                        continue
                else:
                    sc = 1
                pos = int(r["position"])
                if subset == "random300":
                    r_keys.add(tk)
                    by_t.setdefault(tk, {})[pos] = sc
                elif tk in r_keys:
                    by_t.setdefault(tk, {})[pos] = sc
        if missing_s2:
            log.warning("GLM %s sparse: %d stage-1 >= 2 rows missing stage-2 (skipped)", pol, missing_s2)
        for tk, pos_scores in sorted(by_t.items()):
            item_id = tk.split("|")[1] if "|" in tk else tk
            n_ge8 = sum(1 for sc in pos_scores.values() if sc >= 8)
            rows.append((i, item_id, n_ge8, len(pos_scores)))
    return {"pa_glm": _encode_sparse_counts("pa_glm", rows)}


def _prepare_other_from_multilayer_olens(ml_dir: Path) -> dict[str, str]:
    """Compute AITA & Loans sparse counts directly from HF multilayer_olens/ exports."""
    outputs: dict[str, str] = {}
    for name, prefix, policies in [
        ("aita_qwen", "aita", ["base", "verdict_only", "judge_27b"]),
        ("loans_qwen", "loan", ["base", "verdict", "judge"]),
    ]:
        items_path = ml_dir / f"{prefix}_sparse_items.json"
        labels_path = _find_first_existing(
            [ml_dir / f"{prefix}_sparse_labels.jsonl", ml_dir / f"{prefix}_sparse_labels.jsonl.gz"],
            f"multilayer_olens {prefix}_sparse_labels",
        )
        items = json.loads(items_path.read_text(encoding="utf-8"))
        key_meta: dict[str, tuple[str, str]] = {}
        for it in items:
            key_meta[it["key"]] = (it["policy"], str(it.get("id", it["key"])))
        key_to_idx = {k: idx for idx, k in enumerate(key_meta)}

        aware_seen: set[int] = set()
        aware_ge2: set[int] = set()
        role_ge8: set[int] = set()
        n_aware = defaultdict(int)
        for d in _iter_jsonl(labels_path):
            kidx = key_to_idx[d["key"]]
            packed = (int(d["layer"]) << 40) | (kidx << 20) | int(d["position"])
            lb = d.get("label")
            if d["prompt"] == "aware":
                if packed not in aware_seen:
                    aware_seen.add(packed)
                    n_aware[kidx] += 1
                if lb is not None and int(lb) >= 2:
                    aware_ge2.add(packed)
            elif d["prompt"] == "role" and lb is not None and int(lb) >= 8:
                role_ge8.add(packed)

        n_ge8 = defaultdict(int)
        for packed in role_ge8:
            if packed in aware_ge2:
                kidx = (packed >> 20) & ((1 << 20) - 1)
                n_ge8[kidx] += 1

        rows: list[tuple[int, str, int, int]] = []
        for k, (pol, tid) in sorted(key_meta.items()):
            if pol not in policies:
                continue
            kidx = key_to_idx[k]
            unit = tid if prefix == "aita" else tid.split("-")[0]
            rows.append((policies.index(pol), unit, n_ge8[kidx], n_aware[kidx]))
        outputs[name] = _encode_sparse_counts(name, rows)
    return outputs


def prepare_other_tasks(source: Path) -> dict[str, str]:
    """Compute Reddit AITA & Canadian Loans sparse counts from multilayer_olens/ or verified stats JSON."""
    ml_dir = source / "multilayer_olens"
    if (ml_dir / "aita_sparse_items.json").exists() and (ml_dir / "loan_sparse_items.json").exists():
        return _prepare_other_from_multilayer_olens(ml_dir)

    stats_path = _find_first_existing(
        [
            source / "figure_numbers" / "fig7_readouts" / "ml_olens_verified_stats.json",
            source / "figure_numbers" / "ml_olens_verified_stats.json",
            source / "paper_audit" / "fig7_previews" / "ml_olens_verified_stats.json",
        ],
        "ml_olens_verified_stats.json or multilayer_olens/ sparse exports",
    )
    data = json.loads(stats_path.read_text(encoding="utf-8"))
    outputs: dict[str, str] = {}
    for name, prefix, policies in [
        ("aita_qwen", "aita", ["base", "verdict_only", "judge_27b"]),
        ("loans_qwen", "loan", ["base", "verdict", "judge"]),
    ]:
        rows: list[tuple[int, str, int, int]] = []
        for i, policy in enumerate(policies):
            summaries = data[f"{prefix}_sparse"]["policies"][policy]["tx_rows"]
            for r in summaries:
                unit = r["tid"] if prefix == "aita" else r["tid"].split("-")[0]
                rows.append((i, unit, int(r["n_ge8"]), int(r["n_aware"])))
        outputs[name] = _encode_sparse_counts(name, rows)
    return outputs


def main() -> None:
    work = Path(os.getenv("MR_WORK_DIR", "data"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=work,
        help="Root directory of downloaded HF exports or local work tree (default: $MR_WORK_DIR or data/)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for sparse count JSONs (default: $MR_WORK_DIR/figure_numbers/fig7_readouts)",
    )
    args = parser.parse_args()
    source = args.source
    out = args.out or (work / "figure_numbers" / "fig7_readouts")

    outputs: dict[str, str] = {}
    outputs.update(prepare_other_tasks(source))
    outputs.update(prepare_deepseek(source))
    outputs.update(prepare_glm(source))
    outputs.update(prepare_qwen_11layer(source))

    out.mkdir(parents=True, exist_ok=True)
    for name, payload in outputs.items():
        dest = out / f"{name}.json"
        dest.write_text(payload, encoding="utf-8")
        rows = json.loads(payload)
        by_pol = defaultdict(lambda: [0, 0])
        for pol, _scan, _u, ge8, _n in rows:
            by_pol[pol][1] += 1
            if ge8 > 0:
                by_pol[pol][0] += 1
        summary = ", ".join(f"c{p}={k}/{n} ({100*k/n:.1f}%)" for p, (k, n) in sorted(by_pol.items()))
        log.info("Wrote %s: %s", dest, summary)


if __name__ == "__main__":
    main()
