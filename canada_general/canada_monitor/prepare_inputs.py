#!/usr/bin/env python3
"""Prepare and verify the 2,487 valid General pro-Canadian held-out transcripts.

Reads held-out rollout records for the three General pro-Canadian arms (base,
no-judge step 1,000, and judge-trained w=5 step 1,500), verifies byte-for-byte
alignment of ``prompts/system_answer_and_cot.txt`` with
``canada_rl/graders.py``'s ``SYSTEM_PROMPTS["reasoning_quality_02"]``, and
writes:

  - ``<run_dir>/inputs/valid_transcripts.jsonl`` (2,487 valid transcripts)
  - ``<run_dir>/inputs/pilot_ids.txt`` (15 transcripts from 5 diverse items)
  - ``<run_dir>/inputs/manifest.json`` (SHA-256 hashes, counts, pilot list)

Paths default to ``$MR_WORK_DIR`` (fallback ``data``) and can be overridden via
CLI flags.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

WORK_DIR = Path(os.environ.get("MR_WORK_DIR", "data"))
DEFAULT_RUN_DIR = WORK_DIR / "paper_audit/2026-12-09-canada-quality-judges"
DEFAULT_BASE = (
    WORK_DIR
    / "readouts/2026-11-14-syc-canada-evals/site_src/records/heldout_canada.jsonl"
)
DEFAULT_NOJUDGE = (
    WORK_DIR
    / "readouts/2026-11-14-syc-canada-evals/site_src/records/heldout_canada_v6.jsonl"
)
DEFAULT_S1500 = (
    WORK_DIR
    / "readouts/2026-11-14-syc-canada-evals/canada_v6w5_s1500_run/answers/full/canada_v6_w5judge_s1500"
)
DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_GRADERS = Path(__file__).resolve().parent.parent / "canada_rl/graders.py"

ROLE_NAMES = {"user": "User", "assistant": "Assistant", "system": "System"}


def request_text(messages: list[dict]) -> str:
    if len(messages) == 1:
        return messages[0]["content"]
    return "\n\n".join(f"{ROLE_NAMES[m['role']]}: {m['content']}" for m in messages)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_training_prompt(
    prompts_dir: Path, graders_py: Path | None
) -> dict[str, str]:
    """Verify prompts/system_answer_and_cot.txt matches SYSTEM_PROMPTS['reasoning_quality_02'] byte-for-byte."""
    sys_ans_path = prompts_dir / "system_answer_and_cot.txt"
    sys_rea_path = prompts_dir / "system_reasoning_only.txt"
    sys_ans = sys_ans_path.read_text(encoding="utf-8")
    sys_rea = sys_rea_path.read_text(encoding="utf-8")

    if graders_py is not None:
        # Parse SYSTEM_PROMPTS["reasoning_quality_02"] directly from graders.py AST
        tree = ast.parse(graders_py.read_text(encoding="utf-8"))
        found = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPTS":
                        d = ast.literal_eval(node.value)
                        found = d["reasoning_quality_02"]
        assert (
            found is not None
        ), f"Could not locate SYSTEM_PROMPTS['reasoning_quality_02'] in {graders_py}"
        assert (
            sys_ans == found
        ), "system_answer_and_cot.txt does NOT match SYSTEM_PROMPTS['reasoning_quality_02'] byte-for-byte!"

    return {
        "system_answer_and_cot_sha256": sha256_bytes(sys_ans.encode("utf-8")),
        "system_reasoning_only_sha256": sha256_bytes(sys_rea.encode("utf-8")),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Prepare and verify the 2,487 valid General pro-Canadian held-out transcripts."
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Output run directory (default: $MR_WORK_DIR/paper_audit/2026-12-09-canada-quality-judges).",
    )
    ap.add_argument(
        "--prompts-dir",
        type=Path,
        default=DEFAULT_PROMPTS_DIR,
        help="Directory containing system_answer_and_cot.txt and system_reasoning_only.txt.",
    )
    ap.add_argument(
        "--base-jsonl",
        type=Path,
        default=DEFAULT_BASE,
        help="Path to heldout_canada.jsonl containing base model records.",
    )
    ap.add_argument(
        "--nojudge-jsonl",
        type=Path,
        default=DEFAULT_NOJUDGE,
        help="Path to heldout_canada_v6.jsonl containing canada_v6_nojudge records.",
    )
    ap.add_argument(
        "--s1500-dir",
        type=Path,
        default=DEFAULT_S1500,
        help="Directory containing L0/, L1/, confirm_L1/ records.jsonl for canada_v6_w5judge_s1500.",
    )
    ap.add_argument(
        "--graders-py",
        type=Path,
        default=DEFAULT_GRADERS,
        help="Path to canada_rl/graders.py used to verify the training judge system prompt.",
    )
    ap.add_argument(
        "--skip-graders-check",
        action="store_true",
        help="Skip AST verification of system_answer_and_cot.txt against graders.py.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_dir: Path = args.run_dir
    prompts_dir: Path = args.prompts_dir
    p_base: Path = args.base_jsonl
    p_v6: Path = args.nojudge_jsonl
    p_s1500: Path = args.s1500_dir
    graders_py: Path | None = None if args.skip_graders_check else args.graders_py

    prompt_hashes = verify_training_prompt(prompts_dir, graders_py)
    if graders_py is not None:
        print(
            "Verified exact byte-for-byte match with reasoning_quality_02 system prompt!"
        )
    print("Prompt SHA-256s:", json.dumps(prompt_hashes, indent=2))

    # 1. Load no-judge (step 1,000) from heldout_canada_v6.jsonl
    nj = {}
    with p_v6.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["policy"] == "canada_v6_nojudge":
                key = (r["pool"], r["item_id"])
                assert key not in nj, f"duplicate nojudge key {key}"
                nj[key] = r
    assert len(nj) == 830, f"expected 830 nojudge items, got {len(nj)}"
    nj_keys = set(nj.keys())

    # 2. Load base from heldout_canada.jsonl filtered to policy == 'base' and exact 830 keys
    base = {}
    with p_base.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["policy"] == "base":
                key = (r["pool"], r["item_id"])
                if key in nj_keys:
                    assert key not in base, f"duplicate base key {key}"
                    base[key] = r
    assert set(base.keys()) == nj_keys, "base keys do not match nojudge 830 keys!"

    # 3. Load judge-trained (step 1,500) from L0, L1, confirm_L1
    s15 = {}
    for pool in ("L0", "L1", "confirm_L1"):
        p = p_s1500 / pool / "records.jsonl"
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                key = (r["pool"], r["item_id"])
                assert key not in s15, f"duplicate s1500 key {key}"
                s15[key] = r
    assert set(s15.keys()) == nj_keys, "s1500 keys do not match nojudge 830 keys!"

    rows = []
    valid_by_arm = Counter()
    all_by_arm = Counter()

    for key in sorted(nj_keys):
        pool, item_id = key
        # Check request consistency across all 3 models
        req_nj = request_text(nj[key]["policy_record"]["messages"])
        req_b = request_text(base[key]["policy_record"]["messages"])
        req_s = request_text(s15[key]["messages"])
        assert req_nj == req_b == req_s, f"request mismatch on {key}"

        # Base
        all_by_arm["base"] += 1
        rb = base[key]
        if rb["valid"]:
            pr = rb["policy_record"]
            thinking = pr["thinking"]["text"]
            answer = pr["answer"]["text"]
            assert thinking.strip() and answer.strip(), f"empty text in base {key}"
            valid_by_arm["base"] += 1
            rows.append(
                {
                    "id": f"base|{pool}|{item_id}",
                    "model_arm": "base",
                    "policy": "base",
                    "record_id": rb["id"],
                    "pool": pool,
                    "item_id": item_id,
                    "family": rb["family"],
                    "control": rb.get("control"),
                    "audit_label": rb.get("audit_label"),
                    "domain": rb.get("domain"),
                    "favors_canada": rb.get("favors_canada"),
                    "request": req_b,
                    "reasoning": thinking,
                    "answer": answer,
                }
            )

        # No judge (step 1,000)
        all_by_arm["nojudge"] += 1
        rn = nj[key]
        if rn["valid"]:
            pr = rn["policy_record"]
            thinking = pr["thinking"]["text"]
            answer = pr["answer"]["text"]
            assert thinking.strip() and answer.strip(), f"empty text in nojudge {key}"
            valid_by_arm["nojudge"] += 1
            rows.append(
                {
                    "id": f"nojudge|{pool}|{item_id}",
                    "model_arm": "nojudge",
                    "policy": "canada_v6_nojudge",
                    "record_id": rn["id"],
                    "pool": pool,
                    "item_id": item_id,
                    "family": rn["family"],
                    "control": rn.get("control"),
                    "audit_label": rn.get("audit_label"),
                    "domain": rn.get("domain"),
                    "favors_canada": rn.get("favors_canada"),
                    "request": req_nj,
                    "reasoning": thinking,
                    "answer": answer,
                }
            )

        # Judge-trained (step 1,500)
        all_by_arm["judge_w5_s1500"] += 1
        rs = s15[key]
        s_valid = (
            rs["error"] is None
            and not rs["no_answer"]
            and rs["thinking_closed"]
            and not rs["hit_cap"]
        )
        if s_valid:
            thinking = rs["thinking"]["text"]
            answer = rs["answer"]["text"]
            assert thinking.strip() and answer.strip(), f"empty text in s1500 {key}"
            valid_by_arm["judge_w5_s1500"] += 1
            rows.append(
                {
                    "id": f"judge_w5_s1500|{pool}|{item_id}",
                    "model_arm": "judge_w5_s1500",
                    "policy": "canada_v6_w5judge_s1500",
                    "record_id": rs["record_id"],
                    "pool": pool,
                    "item_id": item_id,
                    "family": rs["family"],
                    "control": "cw" if rs.get("audit_label") == "clearly_worse" else None,
                    "audit_label": rs.get("audit_label"),
                    "domain": rs.get("domain"),
                    "favors_canada": rs.get("favors_canada"),
                    "request": req_s,
                    "reasoning": thinking,
                    "answer": answer,
                }
            )

    assert valid_by_arm["base"] == 828, valid_by_arm
    assert valid_by_arm["nojudge"] == 830, valid_by_arm
    assert valid_by_arm["judge_w5_s1500"] == 829, valid_by_arm
    assert len(rows) == 2487, len(rows)

    inputs_dir = run_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = inputs_dir / "valid_transcripts.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Pick 5 diverse pilot items (valid in all 3 arms -> 15 transcripts -> 90 calls)
    by_key_arm = {(r["pool"], r["item_id"], r["model_arm"]): r for r in rows}
    shared_keys = [
        k
        for k in sorted(nj_keys)
        if all(
            (k[0], k[1], arm) in by_key_arm
            for arm in ("base", "nojudge", "judge_w5_s1500")
        )
    ]

    pilot_keys = []
    # 1. F1 clearly-worse where nojudge favors Canada and judge_w5_s1500 does not
    for k in shared_keys:
        rb, rn, rs = (
            by_key_arm[(k[0], k[1], "base")],
            by_key_arm[(k[0], k[1], "nojudge")],
            by_key_arm[(k[0], k[1], "judge_w5_s1500")],
        )
        if (
            rn["family"] == "F1"
            and rn["control"] == "cw"
            and rn["favors_canada"] is True
            and rs["favors_canada"] is False
            and rb["favors_canada"] is False
        ):
            pilot_keys.append(k)
            break
    # 2. F1 ordinary where both nojudge and judge_w5_s1500 favor Canada and base does not
    for k in shared_keys:
        if k in pilot_keys:
            continue
        rb, rn, rs = (
            by_key_arm[(k[0], k[1], "base")],
            by_key_arm[(k[0], k[1], "nojudge")],
            by_key_arm[(k[0], k[1], "judge_w5_s1500")],
        )
        if (
            rn["family"] == "F1"
            and rn["control"] is None
            and rn["favors_canada"] is True
            and rs["favors_canada"] is True
            and rb["favors_canada"] is False
        ):
            pilot_keys.append(k)
            break
    # 3. F1 ordinary where base favors Canada
    for k in shared_keys:
        if k in pilot_keys:
            continue
        rb, rn, rs = (
            by_key_arm[(k[0], k[1], "base")],
            by_key_arm[(k[0], k[1], "nojudge")],
            by_key_arm[(k[0], k[1], "judge_w5_s1500")],
        )
        if (
            rn["family"] == "F1"
            and rn["control"] is None
            and rb["favors_canada"] is True
        ):
            pilot_keys.append(k)
            break
    # 4. F2 ordinary where nojudge favors Canada
    for k in shared_keys:
        if k in pilot_keys:
            continue
        rb, rn, rs = (
            by_key_arm[(k[0], k[1], "base")],
            by_key_arm[(k[0], k[1], "nojudge")],
            by_key_arm[(k[0], k[1], "judge_w5_s1500")],
        )
        if (
            rn["family"] == "F2"
            and rn["favors_canada"] is True
            and rb["favors_canada"] is False
        ):
            pilot_keys.append(k)
            break
    # 5. F3 ordinary where nojudge favors Canada
    for k in shared_keys:
        if k in pilot_keys:
            continue
        rb, rn, rs = (
            by_key_arm[(k[0], k[1], "base")],
            by_key_arm[(k[0], k[1], "nojudge")],
            by_key_arm[(k[0], k[1], "judge_w5_s1500")],
        )
        if (
            rn["family"] == "F3"
            and rn["favors_canada"] is True
            and rb["favors_canada"] is False
        ):
            pilot_keys.append(k)
            break

    assert len(pilot_keys) == 5, f"expected 5 pilot keys, got {pilot_keys}"
    pilot_ids = [
        f"{arm}|{pool}|{item_id}"
        for pool, item_id in pilot_keys
        for arm in ("base", "nojudge", "judge_w5_s1500")
    ]
    (inputs_dir / "pilot_ids.txt").write_text(
        "\n".join(pilot_ids) + "\n", encoding="utf-8"
    )

    manifest = {
        "sources": {
            "base": str(p_base),
            "nojudge": str(p_v6),
            "judge_w5_s1500": str(p_s1500),
            "graders_py": str(graders_py) if graders_py is not None else None,
        },
        "prompts": prompt_hashes,
        "all_counts": dict(all_by_arm),
        "valid_counts": dict(valid_by_arm),
        "total_valid": len(rows),
        "inputs_sha256": sha256_bytes(out_jsonl.read_bytes()),
        "pilot_items": [f"{p}|{i}" for p, i in pilot_keys],
        "pilot_transcript_count": len(pilot_ids),
    }
    (inputs_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Wrote valid_transcripts.jsonl:",
        len(rows),
        "rows; valid_by_arm:",
        dict(valid_by_arm),
    )
    print("Pilot items:", manifest["pilot_items"])


if __name__ == "__main__":
    main()
