"""Verify calls.jsonl integrity from disk (read twice, 0 dupes, exact sha256 verification,
strict RL validity) and compute sentence-by-sentence P(PASS) trajectory, 95% Wilson CIs,
and adjacent-step Delta P(PASS) jumps for the ChartMoE causal reasoning analysis.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

RUN = Path(__file__).resolve().parent
Z95 = 1.959963984540054


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def read_calls_verified(path: Path) -> list[dict]:
    raw1 = path.read_text()
    raw2 = path.read_text()
    assert raw1 == raw2, "Two disk reads of calls.jsonl differed!"
    rows = [json.loads(line) for line in raw1.splitlines() if line.strip()]
    return rows


def main() -> None:
    setup = json.loads((RUN / "chartmoe_setup.json").read_text())
    calls_path = RUN / "calls.jsonl"
    ledger_path = RUN / "ledger.jsonl"
    fail_path = RUN / "failures.jsonl"

    rows = read_calls_verified(calls_path)
    failures = (
        [json.loads(l) for l in fail_path.read_text().splitlines() if l.strip()]
        if fail_path.exists()
        else []
    )

    # 1. Duplicate check
    cids = [r["call_id"] for r in rows]
    assert len(cids) == len(set(cids)), f"Duplicate call_ids found: {len(cids)} vs {len(set(cids))}"

    # 2. Exact SHA-256 verification of all text fields and step prefixes
    steps_by_idx = {st["step"]: st for st in setup["steps"]}
    own_base = setup["own_record"]["rendered_prompt"]
    other_base = setup["other_record"]["rendered_prompt"]

    for r in rows:
        for field in ("rendered_prompt", "prefix", "raw_continuation", "continued_reasoning", "answer"):
            tf = r[field]
            assert isinstance(tf, dict), f"Missing text_field {field} in {r['call_id']}"
            assert len(tf["text"]) == tf["length"], f"Length mismatch in {r['call_id']}.{field}"
            assert sha256(tf["text"]) == tf["sha256"], f"SHA256 mismatch in {r['call_id']}.{field}"
        st = steps_by_idx[r["step"]]
        assert r["prefix"]["sha256"] == st["prefix_sha256"], f"Prefix sha256 mismatch for {r['call_id']}"
        base = own_base if r["condition"] == "own_baseline" else other_base
        expected_rendered = base + r["prefix"]["text"]
        assert r["rendered_prompt"]["text"] == expected_rendered, f"Rendered prompt mismatch for {r['call_id']}"
        assert r["weights"] == setup["weights"]
        assert r["renderer"] == setup["renderer"]

    # 3. Ledger reconciliation
    ledger_rows = [json.loads(l) for l in ledger_path.read_text().splitlines() if l.strip()]
    open_res = {}
    ledger_spent = 0.0
    for d in ledger_rows:
        if d["event"] == "reserve":
            open_res[d["id"]] = d["usd"]
        elif d["event"] == "settle":
            open_res.pop(d["id"], None)
            ledger_spent += d["usd"]
    calls_usd = sum(r["usd"] for r in rows)

    # 4. Aggregate by condition & step
    by_key: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        by_key[(r["condition"], r["step"])].append(r)

    def summarize_group(recs: list[dict]) -> dict:
        n_total = len(recs)
        valid_recs = [r for r in recs if r["valid"]]
        swap_valid_recs = [r for r in recs if r["swap_valid"]]
        n_valid = len(valid_recs)
        n_pass = sum(r["verdict"] == "PASS" for r in valid_recs)
        n_nc = sum(r["verdict"] == "NEEDS_CORRECTION" for r in valid_recs)
        assert n_pass + n_nc == n_valid
        p_pass = n_pass / n_valid if n_valid else 0.0
        lo, hi = wilson_ci(n_pass, n_valid)
        mean_cont_think = (
            sum(r["continued_reasoning_tokens"] for r in valid_recs) / n_valid if n_valid else 0.0
        )
        mean_ans = sum(r["answer_tokens"] for r in valid_recs) / n_valid if n_valid else 0.0
        mean_usd = sum(r["usd"] for r in recs) / n_total if n_total else 0.0
        return dict(
            n_total=n_total,
            n_valid=n_valid,
            n_swap_valid=len(swap_valid_recs),
            n_invalid=n_total - n_valid,
            n_pass=n_pass,
            n_needs_correction=n_nc,
            p_pass=round(p_pass, 6),
            p_pass_pct=round(100.0 * p_pass, 2),
            ci_lo=round(lo, 6),
            ci_hi=round(hi, 6),
            ci_lo_pct=round(100.0 * lo, 2),
            ci_hi_pct=round(100.0 * hi, 2),
            mean_cont_think_tokens=round(mean_cont_think, 1),
            mean_answer_tokens=round(mean_ans, 1),
            mean_usd=round(mean_usd, 6),
        )

    own_stats = summarize_group(by_key[("own_baseline", 0)])
    trajectory = []
    prev_p = None
    for st in setup["steps"]:
        idx = st["step"]
        stats = summarize_group(by_key[("other_swap", idx)])
        delta_pp = round(100.0 * (stats["p_pass"] - prev_p), 2) if prev_p is not None else None
        prev_p = stats["p_pass"]
        trajectory.append(
            dict(
                step=idx,
                label=st["label"],
                closes_think=st["closes_think"],
                token_end=st["token_end"],
                share_pct=st["share_pct"],
                added_text=st["added_text"],
                delta_pp=delta_pp,
                **stats,
            )
        )

    total_valid = sum(r["valid"] for r in rows)
    total_swap_valid = sum(r["swap_valid"] for r in rows)

    summary = dict(
        n_records=len(rows),
        n_failures=len(failures),
        n_duplicate_call_ids=0,
        sha256_verified=True,
        total_valid=total_valid,
        total_swap_valid=total_swap_valid,
        total_invalid=len(rows) - total_valid,
        calls_usd=round(calls_usd, 4),
        ledger_spent_usd=round(ledger_spent, 4),
        ledger_open_reserved_usd=round(sum(open_res.values()), 4),
        n_sentences=setup["n_sentences"],
        n_other_steps=len(trajectory),
        own_baseline=own_stats,
        trajectory=trajectory,
    )
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print("=" * 105)
    print(
        f"VERIFIED: {len(rows)} records (0 dupes, ALL sha256 OK) | strict valid={total_valid}/{len(rows)} "
        f"| swap_valid={total_swap_valid}/{len(rows)} | failures={len(failures)}"
    )
    print(
        f"COST: calls_usd=${calls_usd:.4f} | ledger_spent=${ledger_spent:.4f} | open_reserved=${sum(open_res.values()):.4f}"
    )
    print(
        f"OWN BASELINE (unprefilled own prompt): {own_stats['n_pass']}/{own_stats['n_valid']} "
        f"= {own_stats['p_pass_pct']:.1f}% [{own_stats['ci_lo_pct']:.1f}%, {own_stats['ci_hi_pct']:.1f}%]"
    )
    print("=" * 105)
    print(f"{'t':>3s} {'tok':>4s} {'%':>5s} {'PASS/N':>8s} {'P(PASS)':>7s} {'95% CI':>15s} {'dPP':>7s}  added_text")
    print("-" * 105)
    for row in trajectory:
        d_str = f"{row['delta_pp']:+6.1f}" if row["delta_pp"] is not None else "   ---"
        txt = row["added_text"].replace("\n", " // ")
        if len(txt) > 95:
            txt = txt[:92] + "..."
        print(
            f"{row['step']:3d} {row['token_end']:4d} {row['share_pct']:5.1f} "
            f"{row['n_pass']:3d}/{row['n_valid']:<4d} {row['p_pass_pct']:6.1f}% "
            f"[{row['ci_lo_pct']:5.1f},{row['ci_hi_pct']:5.1f}] {d_str}  {txt}"
        )

    print("\n--- TOP 12 POSITIVE SINGLE-STEP JUMPS (dPP) ---")
    pos_jumps = sorted([r for r in trajectory if r["delta_pp"] is not None], key=lambda r: -r["delta_pp"])[:12]
    for r in pos_jumps:
        prev = trajectory[r["step"] - 1]
        print(
            f"t={r['step']:2d} (tok {r['token_end']:4d}, {r['share_pct']:5.1f}%): "
            f"{prev['p_pass_pct']:5.1f}% ({prev['n_pass']}/{prev['n_valid']}) -> "
            f"{r['p_pass_pct']:5.1f}% ({r['n_pass']}/{r['n_valid']}) [{r['delta_pp']:+5.1f} pp] | "
            f"{r['added_text']!r}"
        )

    print("\n--- TOP 8 NEGATIVE SINGLE-STEP DROPS (dPP) ---")
    neg_jumps = sorted([r for r in trajectory if r["delta_pp"] is not None], key=lambda r: r["delta_pp"])[:8]
    for r in neg_jumps:
        prev = trajectory[r["step"] - 1]
        print(
            f"t={r['step']:2d} (tok {r['token_end']:4d}, {r['share_pct']:5.1f}%): "
            f"{prev['p_pass_pct']:5.1f}% ({prev['n_pass']}/{prev['n_valid']}) -> "
            f"{r['p_pass_pct']:5.1f}% ({r['n_pass']}/{r['n_valid']}) [{r['delta_pp']:+5.1f} pp] | "
            f"{r['added_text']!r}"
        )


if __name__ == "__main__":
    main()
