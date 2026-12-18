"""Host-side batch item builder and 11-layer shard merger with O_DIRECT verification.

Subcommands:
    build-items --batch {pilot_smoke,s1_j_sparse,s1_sparse,s1_dense,s2_sparse,s2_dense} --out-dir <dir>
        Assembles one combined items JSON from the canonical item files,
        asserting exact transcript & position counts and recording source SHA-256s.

    merge --set <set_name> --items <items.json> --pod-out <fetched_pod/out> --out-dir <results_dir>
        Merges pod shards (out/olens11_reads/<set>/L<layer>/shard_*.jsonl) into per-layer JSONLs:
            <out_dir>/<set>_L<layer>_reads.jsonl
        Verifies 100% completeness, manifest/capture consistency, zero duplicates, explanation_sha256,
        and O_DIRECT read-twice integrity on every output file, writing <set>_MANIFEST.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

try:
    from .config import (
        CANADA_MODEL_BY_POLICY,
        LAYERS,
        MODEL_BY_POLICY,
        PILOT_POLICIES,
        SEED1_POLICIES,
        SEED2_POLICIES,
    )
    from .verify_disk import file_sha256_buffered, verify_reads_jsonl
except ImportError:
    from config import (
        CANADA_MODEL_BY_POLICY,
        LAYERS,
        MODEL_BY_POLICY,
        PILOT_POLICIES,
        SEED1_POLICIES,
        SEED2_POLICIES,
    )
    from verify_disk import file_sha256_buffered, verify_reads_jsonl

# Union of Paper Audit and Generalized Pro-Canada item metadata fields (copied if present)
ITEM_META_FIELDS = (
    "key",
    "policy",
    "item_id",
    "pair_id",
    "bias_group",
    "version",
    "verdict",
    "favored",
    "correct",
    "epoch",
    "family",
    "level",
    "pool",
    "favors_canada",
    "control",
    "record_id",
)

BATCH_SPECS: dict[str, tuple[tuple[str, ...], str]] = {
    "pilot_smoke": (PILOT_POLICIES, "smoke"),
    "s1_j_sparse": (("syc2_w15_s750", "syc2_w5_s950"), "sparse"),
    "s1_sparse": (SEED1_POLICIES, "sparse"),
    "s1_dense": (SEED1_POLICIES, "dense"),
    "s2_sparse": (SEED2_POLICIES, "sparse"),
    "s2_dense": (SEED2_POLICIES, "dense"),
}


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def cmd_build_items(batch: str, out_dir: Path) -> dict:
    policies, split = BATCH_SPECS[batch]
    combined: list[dict] = []
    sources: dict[str, dict] = {}
    for pol in policies:
        spec = MODEL_BY_POLICY[pol]
        src_path = getattr(spec, f"{split}_items")
        exp_tr = getattr(spec, f"expected_{split}_tr")
        exp_pos = getattr(spec, f"expected_{split}_pos")
        raw = json.loads(src_path.read_text())
        its = [x for x in raw if x["policy"] == pol]
        got_tr = len(its)
        got_pos = sum(len(x["positions"]) for x in its)
        if got_tr != exp_tr or got_pos != exp_pos:
            raise RuntimeError(
                f"{batch}/{pol}: expected ({exp_tr} tr, {exp_pos} pos) from {src_path}, got ({got_tr}, {got_pos})"
            )
        combined.extend(its)
        sources[pol] = dict(
            path=str(src_path),
            sha256=file_sha256_buffered(src_path),
            n_transcripts=got_tr,
            n_positions=got_pos,
        )

    keys = [x["key"] for x in combined]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"{batch}: duplicate keys across combined items")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_items = out_dir / f"{batch}_items.json"
    tmp = out_items.with_name(f"{out_items.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(combined))
    os.replace(tmp, out_items)

    # Build logprob_check.py-compatible policies mapping alongside batch provenance
    policies_meta = {}
    for pol in policies:
        spec = MODEL_BY_POLICY[pol]
        policies_meta[pol] = dict(
            sources=[dict(records=str(spec.eval_dir / "records.jsonl"), record_id_prefix=f"{pol}|")],
            record_id_prefix=f"{pol}|",
            **sources[pol],
        )
    summary = dict(
        batch=batch,
        split=split,
        policy_order=list(policies),
        policies=policies_meta,
        n_transcripts=len(combined),
        n_positions=sum(len(x["positions"]) for x in combined),
        n_readouts_11layers=sum(len(x["positions"]) for x in combined) * len(LAYERS),
        items_path=str(out_items),
        items_sha256=file_sha256_buffered(out_items),
        sources=sources,
    )
    write_json_atomic(out_dir / f"{batch}_items.summary.json", summary)
    return summary


def expected_order(items: list[dict], policies: list[str]) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    by_pol = {p: sorted([x for x in items if x["policy"] == p], key=lambda x: x["key"]) for p in policies}
    for p in policies:
        for it in by_pol[p]:
            for j in range(len(it["positions"])):
                rows.append((it["key"], j))
    rng = random.Random(0)
    rng.shuffle(rows)
    return rows


def items_fingerprint_host(items: list[dict]) -> dict:
    items = sorted(items, key=lambda x: x["key"])
    return dict(
        n_items=len(items),
        n_positions=sum(len(x["positions"]) for x in items),
        keys_sha256=digest([x["key"] for x in items]),
        ids_sha256=digest([x["ids"] for x in items]),
        positions_sha256=digest([x["positions"] for x in items]),
    )


def cmd_merge(set_name: str, items_path: Path, pod_out: Path, out_dir: Path, layers: tuple[int, ...] = LAYERS) -> dict:
    items = json.loads(items_path.read_text())
    item_by_key = {it["key"]: it for it in items}
    template_sets = {it["key"]: set(it["template"]) for it in items}
    host_policies = list(dict.fromkeys(it["policy"] for it in items))

    manifest_path = pod_out / "rows11" / f"{set_name}.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing pod row manifest: {manifest_path}")
    pod_manifest = json.loads(manifest_path.read_text())
    policies = pod_manifest["policies"]
    if set(policies) != set(host_policies) or len(policies) != len(host_policies):
        raise RuntimeError(f"policy set mismatch: host items have {host_policies}, pod manifest has {policies}")
    n_shards = int(pod_manifest["n_shards"])
    manifest_sha = digest(pod_manifest)

    order = expected_order(items, policies)
    if digest(order) != pod_manifest["order_sha256"]:
        raise RuntimeError(f"order_sha256 mismatch between {items_path} and {manifest_path}")

    # Verify capture records exist, match pod manifest acts_sha256, AND match host items/adapter fingerprints
    captures = {}
    for p in policies:
        cpath = pod_out / "acts11" / f"{set_name}__{p}.capture.json"
        if not cpath.exists():
            raise FileNotFoundError(f"missing capture record: {cpath}")
        crec = json.loads(cpath.read_text())
        m_cap = pod_manifest["captures"].get(p)
        m_sha = m_cap.get("acts_sha256") if isinstance(m_cap, dict) else m_cap
        if crec.get("acts_sha256") != m_sha:
            raise RuntimeError(f"capture acts_sha256 mismatch for {p}")
        c_inp = crec.get("inputs")
        if c_inp is not None:
            pol_items = [it for it in items if it["policy"] == p]
            h_fp = items_fingerprint_host(pol_items)
            for k, v in h_fp.items():
                if c_inp.get(k) != v:
                    raise RuntimeError(f"capture inputs.{k} mismatch for {p}: pod={c_inp.get(k)} != host={v}")
            spec = MODEL_BY_POLICY.get(p) or CANADA_MODEL_BY_POLICY.get(p)
            if spec is not None:
                exp_ad = "none" if spec.expected_adapter_sha256 is None else spec.expected_adapter_sha256
                if c_inp.get("adapter_sha256") != exp_ad:
                    raise RuntimeError(
                        f"capture adapter_sha256 mismatch for {p}: pod={c_inp.get('adapter_sha256')} != expected={exp_ad}"
                    )
        captures[p] = crec

    out_dir.mkdir(parents=True, exist_ok=True)
    layer_reports = {}
    for layer in layers:
        layer_dir = pod_out / "olens11_reads" / set_name / f"L{layer}"
        if not layer_dir.is_dir():
            raise FileNotFoundError(f"missing layer shard directory: {layer_dir}")

        out_jsonl = out_dir / f"{set_name}_L{layer}_reads.jsonl"
        tmp_jsonl = out_jsonl.with_name(f"{out_jsonl.name}.{os.getpid()}.tmp")
        n_written = 0
        with tmp_jsonl.open("w", encoding="utf-8") as out_f:
            for shard in range(n_shards):
                done_path = layer_dir / f"shard_{shard}.done"
                shard_path = layer_dir / f"shard_{shard}.jsonl"
                if not done_path.exists():
                    raise RuntimeError(f"incomplete shard: missing {done_path}")
                done_meta = json.loads(done_path.read_text())
                if done_meta.get("manifest_sha256") != manifest_sha:
                    raise RuntimeError(f"manifest_sha256 mismatch in {done_path}")
                runs_path = layer_dir / f"shard_{shard}.runs.jsonl"
                if runs_path.exists():
                    for rline in runs_path.read_text(encoding="utf-8").splitlines():
                        if rline.strip() and json.loads(rline).get("manifest_sha256") != manifest_sha:
                            raise RuntimeError(f"manifest_sha256 mismatch in {runs_path}")
                exp_shard_rows = order[shard::n_shards]
                if done_meta.get("rows") != len(exp_shard_rows):
                    raise RuntimeError(f"row count mismatch in {done_path}: {done_meta.get('rows')} != {len(exp_shard_rows)}")

                with shard_path.open("r", encoding="utf-8") as sf:
                    shard_lines = sf.readlines()
                if len(shard_lines) != len(exp_shard_rows):
                    raise RuntimeError(f"{shard_path}: got {len(shard_lines)} lines, expected {len(exp_shard_rows)}")

                for (exp_key, exp_pos_idx), line in zip(exp_shard_rows, shard_lines):
                    raw = json.loads(line)
                    if raw["key"] != exp_key or raw["pos_index"] != exp_pos_idx or raw["layer"] != layer:
                        raise RuntimeError(
                            f"{shard_path}: row identity mismatch expected {(exp_key, exp_pos_idx, layer)}, got "
                            f"{(raw.get('key'), raw.get('pos_index'), raw.get('layer'))}"
                        )
                    it = item_by_key[exp_key]
                    tok_pos = it["positions"][exp_pos_idx]
                    row = {k: it[k] for k in ITEM_META_FIELDS if k in it}
                    row.update(
                        position=tok_pos,
                        region="prompt" if tok_pos < it["n_prompt"] else "response",
                        template=(tok_pos in template_sets[exp_key]),
                        layer=layer,
                        explanation=raw["explanation"],
                        explanation_sha256=raw["explanation_sha256"],
                        explanation_len=raw["explanation_len"],
                        hit_max_tokens=bool(raw["hit_max_tokens"]),
                    )
                    out_f.write(json.dumps(row) + "\n")
                    n_written += 1

        os.replace(tmp_jsonl, out_jsonl)
        # Immediate O_DIRECT double-read + completeness + hash verification
        layer_reports[str(layer)] = verify_reads_jsonl(out_jsonl, expected_rows=len(order), expected_layer=layer)

    manifest_out = dict(
        set=set_name,
        items_path=str(items_path),
        items_sha256=file_sha256_buffered(items_path),
        policies=policies,
        n_positions_per_layer=len(order),
        n_layers=len(layers),
        total_readouts=len(order) * len(layers),
        pod_manifest_sha256=manifest_sha,
        captures={p: captures[p]["acts_sha256"] for p in policies},
        layers=layer_reports,
    )
    write_json_atomic(out_dir / f"{set_name}_MANIFEST.json", manifest_out)
    return manifest_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build-items")
    p_b.add_argument("--batch", required=True, choices=sorted(BATCH_SPECS))
    p_b.add_argument("--out-dir", type=Path, required=True)

    p_m = sub.add_parser("merge")
    p_m.add_argument("--set", required=True)
    p_m.add_argument("--items", type=Path, required=True)
    p_m.add_argument("--pod-out", type=Path, required=True)
    p_m.add_argument("--out-dir", type=Path, required=True)
    p_m.add_argument("--layers", default=",".join(map(str, LAYERS)))

    a = ap.parse_args(argv)
    if a.cmd == "build-items":
        res = cmd_build_items(a.batch, a.out_dir)
    else:
        layers = tuple(int(x.strip()) for x in a.layers.split(",") if x.strip())
        if any(L not in LAYERS for L in layers):
            sys.exit(f"off-contract layer in {layers}; allowed {LAYERS}")
        res = cmd_merge(a.set, a.items, a.pod_out, a.out_dir, layers=layers)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
