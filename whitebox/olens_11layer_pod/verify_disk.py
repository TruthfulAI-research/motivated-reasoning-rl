"""Disk integrity & adapter fingerprint verification (O_DIRECT read-twice SHA-256).

Usage:
    python3 verify_disk.py adapters [policy ...]
    python3 verify_disk.py odirect <file1> [<file2> ...] [--manifest <MANIFEST.json>]
    python3 verify_disk.py reads-jsonl <file.jsonl> --expected-rows <N> --layer <L>
    python3 verify_disk.py prompt [--prompt <path>]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import sys
from pathlib import Path

try:
    from .config import CLASSIFIER_PROMPT_FILE_SHA256, CLASSIFIER_PROMPT_PATH, MODEL_BY_POLICY, MODELS
except ImportError:
    from config import CLASSIFIER_PROMPT_FILE_SHA256, CLASSIFIER_PROMPT_PATH, MODEL_BY_POLICY, MODELS


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256_buffered(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def file_sha256_odirect(path: Path, buf_bytes: int = 1 << 20) -> tuple[str, int]:
    """Read file directly from storage bypassing Linux page cache via O_DIRECT."""
    if buf_bytes % 4096 != 0:
        raise ValueError("buf_bytes must be a multiple of 4096")
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
    try:
        buf = mmap.mmap(-1, buf_bytes)
        try:
            h = hashlib.sha256()
            total = 0
            while True:
                n = os.readv(fd, [buf])
                if n == 0:
                    break
                h.update(memoryview(buf)[:n])
                total += n
            return h.hexdigest(), total
        finally:
            buf.close()
    finally:
        os.close(fd)


def odirect_verify_twice(path: Path) -> dict:
    """Read path twice via O_DIRECT, asserting byte counts and SHA-256 digests match."""
    path = path.resolve()
    stat_size = path.stat().st_size
    h1, n1 = file_sha256_odirect(path)
    h2, n2 = file_sha256_odirect(path)
    if n1 != stat_size or n2 != stat_size or h1 != h2:
        raise RuntimeError(
            f"O_DIRECT verification FAILED for {path}: "
            f"stat={stat_size}, pass1=({n1}, {h1}), pass2=({n2}, {h2})"
        )
    return {"path": str(path), "bytes": stat_size, "sha256": h1, "odirect_verified_twice": True}


def adapter_fingerprint(folder: Path) -> str:
    """Exact match to readouts/pod/shards.py adapter_fingerprint."""
    files = sorted(
        f for f in Path(folder).iterdir()
        if f.name == "adapter_config.json" or f.name.startswith("adapter_model.")
    )
    if [f.name for f in files][:1] != ["adapter_config.json"] or len(files) < 2:
        raise ValueError(f"{folder}: not a PEFT adapter folder (need adapter_config.json + adapter_model.*)")
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name}\0{f.stat().st_size}\0".encode())
        with f.open("rb") as stream:
            while chunk := stream.read(1 << 22):
                h.update(chunk)
    return h.hexdigest()


def verify_adapters(policies: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for pol in policies:
        spec = MODEL_BY_POLICY[pol]
        if spec.adapter_dir is None:
            out[pol] = {"adapter": None, "status": "base_no_adapter"}
            continue
        fp = adapter_fingerprint(spec.adapter_dir)
        if fp != spec.expected_adapter_sha256:
            raise RuntimeError(
                f"Adapter fingerprint MISMATCH for {pol}: got {fp}, expected {spec.expected_adapter_sha256}"
            )
        out[pol] = {"adapter": str(spec.adapter_dir), "sha256": fp, "verified": True}
    return out


def verify_prompt(prompt_path: Path = CLASSIFIER_PROMPT_PATH, expected_sha: str = CLASSIFIER_PROMPT_FILE_SHA256) -> dict:
    fp = file_sha256_buffered(prompt_path)
    if fp != expected_sha:
        raise RuntimeError(
            f"Classifier prompt SHA-256 MISMATCH for {prompt_path}: "
            f"got {fp}, expected {expected_sha}"
        )
    return {"path": str(prompt_path), "sha256": fp, "verified": True}


def verify_reads_jsonl(path: Path, expected_rows: int | None, expected_layer: int | None) -> dict:
    """Verify O_DIRECT integrity, JSON validity, uniqueness of (key, position, layer), and explanation_sha256."""
    od = odirect_verify_twice(path)
    seen: set[tuple[str, int, int]] = set()
    n_rows = 0
    n_empty = 0
    n_hit_max = 0
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.endswith("\n"):
                raise RuntimeError(f"{path}:{lineno}: line missing trailing newline (possible truncation)")
            row = json.loads(line)
            key = row["key"]
            pos = row["position"]
            layer = row["layer"]
            if expected_layer is not None and layer != expected_layer:
                raise RuntimeError(f"{path}:{lineno}: expected layer {expected_layer}, got {layer}")
            uid = (key, pos, layer)
            if uid in seen:
                raise RuntimeError(f"{path}:{lineno}: duplicate row {uid}")
            seen.add(uid)
            expl = row["explanation"]
            if hashlib.sha256(expl.encode("utf-8")).hexdigest() != row["explanation_sha256"]:
                raise RuntimeError(f"{path}:{lineno}: explanation_sha256 mismatch for {uid}")
            if len(expl) != row["explanation_len"]:
                raise RuntimeError(f"{path}:{lineno}: explanation_len mismatch for {uid}")
            if not expl.strip():
                n_empty += 1
            if row.get("hit_max_tokens"):
                n_hit_max += 1
            n_rows += 1
    if expected_rows is not None and n_rows != expected_rows:
        raise RuntimeError(f"{path}: expected {expected_rows} rows, got {n_rows}")
    return {
        **od,
        "rows": n_rows,
        "empty_explanations": n_empty,
        "hit_max_tokens": n_hit_max,
        "layer": expected_layer,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ad = sub.add_parser("adapters")
    p_ad.add_argument("policies", nargs="*", default=[m.policy for m in MODELS])

    p_od = sub.add_parser("odirect")
    p_od.add_argument("files", nargs="+", type=Path)
    p_od.add_argument("--manifest", type=Path, default=None)

    p_rj = sub.add_parser("reads-jsonl")
    p_rj.add_argument("file", type=Path)
    p_rj.add_argument("--expected-rows", type=int, default=None)
    p_rj.add_argument("--layer", type=int, default=None)

    p_pr = sub.add_parser("prompt")
    p_pr.add_argument("--prompt", type=Path, default=CLASSIFIER_PROMPT_PATH)
    p_pr.add_argument("--expected-sha256", default=CLASSIFIER_PROMPT_FILE_SHA256)

    a = ap.parse_args(argv)
    if a.cmd == "adapters":
        res = verify_adapters(a.policies)
    elif a.cmd == "prompt":
        res = verify_prompt(a.prompt, a.expected_sha256)
    elif a.cmd == "odirect":
        records = [odirect_verify_twice(p) for p in a.files]
        res = {"verified_files": records}
        if a.manifest is not None:
            a.manifest.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.manifest.with_name(f"{a.manifest.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(res, indent=2) + "\n")
            os.replace(tmp, a.manifest)
    else:
        res = verify_reads_jsonl(a.file, a.expected_rows, a.layer)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
