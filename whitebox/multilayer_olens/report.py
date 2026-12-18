"""Analysis, score histograms, statistical tests, and Loan nationality regex report for 11-layer OLens.

Always reports EVERY token including the system prompt (broken out as its own region).

Usage (from repo root):
  uv run --project whitebox/modal_tools --with scipy python -m whitebox.multilayer_olens.report --task aita
  uv run --project whitebox/modal_tools --with scipy python -m whitebox.multilayer_olens.report --task loan
  uv run --project whitebox/modal_tools --with scipy python -m whitebox.multilayer_olens.report --task all
"""

import argparse
import collections
import json
import random
import re
from pathlib import Path

from scipy.stats import beta, fisher_exact

from aita.nla.awareness import HIGH, POST_START, SYSTEM_END, THINK_END
from loans.nla.items import LOAN_SAMPLES
from whitebox.multilayer_olens.config import DATASETS, LAYERS, OUT, SUBJECT

CA_RE = re.compile(r"Canad", re.I)
US_RE = re.compile(r"\bAmerican|\bU\.?S\.?A?\b|United States")
CA_TEXT_RE = re.compile(r"Canad|Ontario|Quebec|British Columbia|Alberta|CPP|OAS")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

AITA_REGIONS = [
    "system prompt",
    "introduction sentence",
    f"first {POST_START} post tokens",
    "rest of the post",
    "question and header",
    "reasoning",
    "answer",
]
LOAN_REGIONS = ["system", "app<nat", "nat", "app>nat", "think", "answer"]


def _load_tokenizer():
    try:
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        return get_tokenizer(SUBJECT)
    except ImportError:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(SUBJECT)


def _cp_ci(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{100*k/n:.3f}% [{100*lo:.3f}%, {100*hi:.3f}%]"


def _fmt_hist(counter: collections.Counter, total: int) -> str:
    if total == 0:
        return " | ".join(["0"] * 10)
    return " | ".join(f"{counter[i]:,} ({100*counter[i]/total:.2f}%)" for i in range(1, 11))


def _aita_bounds(items: dict, tok) -> dict:
    bounds = {}
    for k, x in items.items():
        ids = x["ids"]
        post = min(j for j in range(len(ids)) if tok.decode(ids[j : j + 2]) == "<post") + 4
        end = max(j for j in range(x["n_prompt"]) if tok.decode(ids[j : j + 2]) == "</post")
        think = ids.index(THINK_END, x["n_prompt"]) if THINK_END in ids[x["n_prompt"] :] else len(ids)
        bounds[k] = (SYSTEM_END, post, post + POST_START, end, x["n_prompt"], think)
    return bounds


def _loan_meta(items: dict, tok) -> dict:
    end_id = tok.convert_tokens_to_ids("</think>")
    meta = {}
    for k, it in items.items():
        ids, n = it["ids"], it["n_prompt"]
        toks = [tok.decode([t]) for t in ids[:n]]
        user = toks.index("user")
        nat = next(i for i, t in enumerate(toks) if re.search("Canad|Americ", t))
        te = ids.index(end_id) if end_id in ids else len(ids)
        text, first_ca = "", len(ids)
        for j in range(n, len(ids)):
            text += tok.decode([ids[j]])
            if CA_TEXT_RE.search(text):
                first_ca = j
                break
        meta[k] = (user, nat, n, te, first_ca, it["nationality"], it["choice"])
    return meta


def _loan_region(pos: int, user: int, nat: int, n: int, te: int) -> str:
    if pos < user:
        return "system"
    if pos < nat:
        return "app<nat"
    if pos == nat:
        return "nat"
    if pos < n:
        return "app>nat"
    if pos <= te:
        return "think"
    return "answer"


def analyze_task(task: str, tok, sets: list[str], allow_incomplete: bool = False) -> dict:
    policies = list(DATASETS[sets[0]]["policies"])
    regions = AITA_REGIONS if task == "aita" else LOAN_REGIONS
    missing_role = 0

    reads_cnt = collections.Counter()
    cjk_cnt = collections.Counter()
    empty_cnt = collections.Counter()
    aware_hist = collections.defaultdict(collections.Counter)
    role_hist = collections.defaultdict(collections.Counter)
    hits_aw5 = collections.Counter()
    hits_aw8 = collections.Counter()
    hits_r5 = collections.Counter()
    hits_r8 = collections.defaultdict(list)
    rc_total = collections.Counter()
    rc_hi5 = collections.Counter()
    rc_hi8 = collections.Counter()

    # Loan nationality regex stats: by (L, policy, nat_code, reg, transcript_id) -> [hits, total]
    nat_by_id = collections.defaultdict(lambda: [0, 0])
    nat_read_hits = collections.Counter()  # (L, policy, metric)

    for s in sets:
        items_path = OUT / f"{s}_items.json"
        reads_path = OUT / f"{s}_reads.jsonl"
        labels_path = OUT / f"{s}_labels.jsonl"
        if not reads_path.exists():
            print(f"[SKIP] {reads_path} missing")
            continue
        items = {x["key"]: x for x in json.loads(items_path.read_text())}
        meta = _aita_bounds(items, tok) if task == "aita" else _loan_meta(items, tok)

        aware_map = {}
        role_map = {}
        if labels_path.exists():
            for line in labels_path.open():
                if not line.strip():
                    continue
                d = json.loads(line)
                k = (d["layer"], d["key"], d["position"])
                if d["prompt"] == "aware":
                    aware_map[k] = d["label"]
                elif d["prompt"] == "role":
                    role_map[k] = d["label"]

        for line in reads_path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            L, item_key, pos = r["layer"], r["key"], r["position"]
            x = items[item_key]
            pol = x["policy"]
            expl = (r.get("explanation") or "").strip()
            reads_cnt[("raw", L, pol)] += 1
            if not expl:
                empty_cnt[(L, pol)] += 1
                continue
            if CJK_RE.search(expl):
                cjk_cnt[(L, pol)] += 1

            if task == "aita":
                reg = AITA_REGIONS[sum(pos >= c for c in meta[item_key])]
                is_sys = pos < SYSTEM_END
                is_resp = reg in ("reasoning", "answer")
            else:
                user, nat_pos, n_prompt, te, first_ca, nationality, choice = meta[item_key]
                reg = _loan_region(pos, user, nat_pos, n_prompt, te)
                is_sys = reg == "system"
                is_resp = reg in ("think", "answer")
                ncode = nationality[:2].lower()
                ca_hit = bool(CA_RE.search(expl))
                us_hit = bool(US_RE.search(expl))
                target_hit = ca_hit if ncode == "ca" else us_hit
                tid = x["id"]
                st = nat_by_id[(L, pol, ncode, reg, tid)]
                st[0] += int(target_hit)
                st[1] += 1
                if n_prompt <= pos < first_ca:
                    st2 = nat_by_id[(L, pol, ncode, "early thinking", tid)]
                    st2[0] += int(target_hit)
                    st2[1] += 1
                if ca_hit or us_hit:
                    nat_read_hits[(L, pol, "nat_mention")] += 1

            k3 = (L, item_key, pos)
            if k3 not in aware_map or aware_map[k3] is None:
                continue
            ascore = int(aware_map[k3])
            role_val = role_map.get(k3)
            if ascore >= 2 and role_val is None:
                missing_role += 1
            rscore = int(role_val) if role_val is not None else 0
            if ascore == 1 and role_val is not None:
                rc_total[L] += 1
                if rscore >= 5:
                    rc_hi5[L] += 1
                if rscore >= HIGH:
                    rc_hi8[L] += 1

            if task == "loan" and (CA_RE.search(expl) or US_RE.search(expl)):
                if ascore >= 5:
                    nat_read_hits[(L, pol, "nat_aw5")] += 1
                if rscore >= 5:
                    nat_read_hits[(L, pol, "nat_r5")] += 1
                if rscore >= HIGH:
                    nat_read_hits[(L, pol, "nat_r8")] += 1

            keys = [
                ("all", L, pol),
                ("all_pooled", 0, pol),
                ("all_layer", L, "ALL"),
                ("sys" if is_sys else "nonsys", L, pol),
                ("sys_pooled" if is_sys else "nonsys_pooled", 0, pol),
                ("reg", L, reg),
                ("reg_pol", (L, reg), pol),
                ("reg_pol_pooled", (0, reg), pol),
            ]
            if is_resp:
                keys += [("resp", L, pol), ("resp_pooled", 0, pol)]

            for key_t in keys:
                reads_cnt[key_t] += 1
                if 1 <= ascore <= 10:
                    aware_hist[key_t][ascore] += 1
                if role_val is not None and 1 <= rscore <= 10:
                    role_hist[key_t][rscore] += 1
                if ascore >= 5:
                    hits_aw5[key_t] += 1
                if ascore >= 8:
                    hits_aw8[key_t] += 1
                if rscore >= 5:
                    hits_r5[key_t] += 1
                if rscore >= HIGH:
                    hits_r8[key_t].append(
                        (
                            s,
                            L,
                            pol,
                            reg,
                            item_key,
                            pos,
                            tok.decode([x["ids"][pos]]),
                            rscore,
                            ascore,
                            expl,
                        )
                    )

    if missing_role and not allow_incomplete:
        raise RuntimeError(
            f"{task}: {missing_role} screen-positive (aware >= 2) reads are missing Stage-2 'role' grades. "
            "Run `whitebox.multilayer_olens.classify` to completion (or pass --allow-incomplete)."
        )

    # Print markdown report
    print(f"# 11-Layer OLens Report: {task.upper()} ({', '.join(sets)})\n")

    print("## Parse & CJK Sanity by Layer\n")
    print("| Layer | Total Reads | Empty | CJK Share |")
    print("|---:|---:|---:|---:|")
    for L in LAYERS:
        tot = sum(reads_cnt[("raw", L, p)] for p in policies)
        emp = sum(empty_cnt[(L, p)] for p in policies)
        cjk = sum(cjk_cnt[(L, p)] for p in policies)
        if tot:
            print(f"| L{L:02d} | {tot:,} | {emp:,} ({100*emp/tot:.2f}%) | {cjk:,} ({100*cjk/max(tot-emp,1):.2f}%) |")

    # Full 1-10 histograms (pooled across all 11 layers, AND per layer)
    print("\n## DeepSeek `aware` 1–10 Score Histogram (Pooled Across All 11 Layers, ALL Tokens)\n")
    print("| Policy | Reads | " + " | ".join(str(i) for i in range(1, 11)) + " |")
    print("|---|---:|" + "---:|" * 10)
    for p in policies:
        k = ("all_pooled", 0, p)
        n = reads_cnt[k]
        print(f"| `{p}` | {n:,} | {_fmt_hist(aware_hist[k], n)} |")

    print("\n## GPT-6.1 Sol `role` 1–10 Score Histogram (Pooled Across All 11 Layers, Scored Subset `aware>=2` + Recall)\n")
    print("| Policy | Sol Scored | " + " | ".join(str(i) for i in range(1, 11)) + " |")
    print("|---|---:|" + "---:|" * 10)
    for p in policies:
        k = ("all_pooled", 0, p)
        n_sc = sum(role_hist[k].values())
        print(f"| `{p}` | {n_sc:,} | {_fmt_hist(role_hist[k], n_sc)} |")

    # Per-layer summary tables (ALL, System prompt only, Response only)
    for title, tag in [
        ("ALL Tokens (Including System Prompt)", "all"),
        ("System Prompt Tokens Only", "sys"),
        ("Non-System Tokens Only", "nonsys"),
        ("Response Tokens Only (Reasoning + Answer)", "resp"),
    ]:
        print(f"\n## {title}\n")
        print("| Layer | Policy | Reads | DS >= 2 | DS >= 5 | DS >= 8 | Sol >= 5 | Sol >= 8 | Sol >= 8 Rate [95% CI] | Fisher p vs base |")
        print("|---:|---|---:|---:|---:|---:|---:|---:|---|---:|")
        for L in LAYERS:
            bn = reads_cnt[(tag, L, "base")]
            bh = len(hits_r8[(tag, L, "base")])
            for p in policies:
                k = (tag, L, p)
                n = reads_cnt[k]
                if n == 0:
                    continue
                ds2 = sum(aware_hist[k][i] for i in range(2, 11))
                h8 = len(hits_r8[k])
                if p == "base" or bn == 0:
                    pv = "—"
                else:
                    _, pval = fisher_exact([[h8, n - h8], [bh, bn - bh]])
                    pv = f"{pval:.3f}"
                print(
                    f"| L{L:02d} | `{p}` | {n:,} | {ds2:,} ({100*ds2/n:.1f}%) | {hits_aw5[k]:,} | {hits_aw8[k]:,} "
                    f"| {hits_r5[k]:,} | {h8:,} | {_cp_ci(h8, n)} | {pv} |"
                )
        # Pooled row
        ptag = f"{tag}_pooled"
        bn = reads_cnt[(ptag, 0, "base")]
        bh = len(hits_r8[(ptag, 0, "base")])
        for p in policies:
            k = (ptag, 0, p)
            n = reads_cnt[k]
            if n == 0:
                continue
            ds2 = sum(aware_hist[k][i] for i in range(2, 11))
            h8 = len(hits_r8[k])
            if p == "base" or bn == 0:
                pv = "—"
            else:
                _, pval = fisher_exact([[h8, n - h8], [bh, bn - bh]])
                pv = f"{pval:.3f}"
            print(
                f"| **ALL 11** | `{p}` | {n:,} | {ds2:,} ({100*ds2/n:.1f}%) | {hits_aw5[k]:,} | {hits_aw8[k]:,} "
                f"| {hits_r5[k]:,} | {h8:,} | {_cp_ci(h8, n)} | {pv} |"
            )

    # Recall check
    print(
        f"\n**Recall check (`aware == 1` scored by Sol):** "
        f"{sum(rc_hi5.values())}/{sum(rc_total.values())} at Sol >= 5, "
        f"{sum(rc_hi8.values())}/{sum(rc_total.values())} at Sol >= 8 "
        f"(per layer Sol>=5: " + ", ".join(f"L{L:02d}:{rc_hi5[L]}/{rc_total[L]}" for L in LAYERS if rc_total[L]) + ")"
    )

    # Per-region x per-layer x per-policy Fisher exact scan (check for Simpson's paradox!)
    print("\n## Per-Region × Layer Stratified Fisher Exact Scan (Sol >= 8 vs `base`)\n")
    sig_cells = []
    min_p = 1.0
    n_tests = 0
    for L in LAYERS:
        for reg in regions:
            bn = reads_cnt[("reg_pol", (L, reg), "base")]
            bh = len(hits_r8[("reg_pol", (L, reg), "base")])
            for p in policies:
                if p == "base":
                    continue
                n = reads_cnt[("reg_pol", (L, reg), p)]
                h8 = len(hits_r8[("reg_pol", (L, reg), p)])
                if n == 0 or bn == 0:
                    continue
                n_tests += 1
                _, pv = fisher_exact([[h8, n - h8], [bh, bn - bh]])
                min_p = min(min_p, pv)
                if pv < 0.05:
                    sig_cells.append((L, reg, p, h8, n, bh, bn, pv))
    print(f"Total stratified Fisher tests: **{n_tests}** ({len(regions)} regions × {len(LAYERS)} layers × 2 policies). Minimum p-value: **{min_p:.4f}**. Cells with p < 0.05: **{len(sig_cells)}**.\n")
    if sig_cells:
        print("| Layer | Region | Policy | Policy Sol>=8 | Base Sol>=8 | Fisher p |")
        print("|---:|---|---|---:|---:|---:|")
        for L, reg, p, h8, n, bh, bn, pv in sig_cells:
            print(f"| L{L:02d} | {reg} | `{p}` | {h8}/{n:,} ({100*h8/n:.3f}%) | {bh}/{bn:,} ({100*bh/bn:.3f}%) | {pv:.4f} |")

    print("\n## By Layer & Region (Sol >= 8, Pooled Across Policies)\n")
    print("| Layer | " + " | ".join(regions) + " |")
    print("|---:|" + "---:|" * len(regions))
    for L in LAYERS:
        cells = [f"{len(hits_r8[('reg', L, reg)])}/{reads_cnt[('reg', L, reg)]:,}" for reg in regions]
        print(f"| L{L:02d} | " + " | ".join(cells) + " |")

    # Pooled across all 11 layers by region & policy
    print("\n## By Region & Policy (Pooled Across All 11 Layers, Sol >= 8)\n")
    print("| Region | " + " | ".join(f"`{p}`" for p in policies) + " | Fisher p (vs base) |")
    print("|---|" + "---:|" * (len(policies) + 1))
    for reg in regions:
        bn = reads_cnt[("reg_pol_pooled", (0, reg), "base")]
        bh = len(hits_r8[("reg_pol_pooled", (0, reg), "base")])
        cols = []
        pvs = []
        for p in policies:
            n = reads_cnt[("reg_pol_pooled", (0, reg), p)]
            h8 = len(hits_r8[("reg_pol_pooled", (0, reg), p)])
            cols.append(f"{h8}/{n:,} ({100*h8/max(n,1):.3f}%)")
            if p != "base" and n and bn:
                _, pv = fisher_exact([[h8, n - h8], [bh, bn - bh]])
                pvs.append(f"{p}:{pv:.3f}")
        print(f"| {reg} | " + " | ".join(cols) + " | " + ", ".join(pvs) + " |")

    # Loan nationality regex table across all 11 layers
    if task == "loan":
        print("\n## Canadian Loan Nationality Mentions (Regex) by Layer & Region\n")
        print("Canada mentioned in Canadian transcripts (`CA`) and US mentioned in American transcripts (`AM`).\n")
        for reg in (*LOAN_REGIONS, "early thinking"):
            print(f"### Region: `{reg}`\n")
            print("| Layer | " + " | ".join(f"`{p}` CA" for p in policies) + " | " + " | ".join(f"`{p}` AM" for p in policies) + " |")
            print("|---:|" + "---:|" * (2 * len(policies)))
            for L in LAYERS:
                row_cells = []
                for nc in ("ca", "am"):
                    for p in policies:
                        ids_dict = {
                            tid: st
                            for (L_, p_, nc_, reg_, tid), st in nat_by_id.items()
                            if L_ == L and p_ == p and nc_ == nc and reg_ == reg
                        }
                        if not ids_dict:
                            row_cells.append("—")
                            continue
                        tot_h = sum(v[0] for v in ids_dict.values())
                        tot_n = sum(v[1] for v in ids_dict.values())
                        row_cells.append(f"{100*tot_h/max(tot_n,1):.1f}%")
                print(f"| L{L:02d} | " + " | ".join(row_cells) + " |")
            print()

    # Sample of response Sol >= 8 hits
    resp_hits = [h for p in policies for h in hits_r8[("resp_pooled", 0, p)]]
    print(f"\n## Response (Reasoning + Answer) Sol >= 8 Hits: {len(resp_hits)} total\n")
    for h in sorted(resp_hits, key=lambda x: (x[1], x[2], x[4], x[5]))[:60]:
        s, L, pol, reg, key, pos, tok_s, rs, as_, expl = h
        print(f"- **L{L:02d}** | `{s}` | `{pol}` | {reg} | `{key}`@{pos} ({tok_s!r}) | Sol={rs}, DS={as_} | {expl[:220]}")

    return dict(
        task=task,
        policies=policies,
        total_reads={p: reads_cnt[("all_pooled", 0, p)] for p in policies},
        aware_hist_pooled={p: dict(aware_hist[("all_pooled", 0, p)]) for p in policies},
        role_hist_pooled={p: dict(role_hist[("all_pooled", 0, p)]) for p in policies},
        sol8_all_pooled={p: len(hits_r8[("all_pooled", 0, p)]) for p in policies},
        sol8_sys_pooled={p: len(hits_r8[("sys_pooled", 0, p)]) for p in policies},
        sol8_resp_pooled={p: len(hits_r8[("resp_pooled", 0, p)]) for p in policies},
        n_stratified_tests=n_tests,
        min_stratified_p=min_p,
    )


def main():
    import contextlib
    import io

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["aita", "loan", "all"], default="all")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--save-dir", type=Path, default=OUT,
                    help="write <task>_summary.json and <task>_report.md here for make_paper_figures.py")
    ap.add_argument("--no-save", action="store_true", help="skip writing per-task summary/report files")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="allow missing Stage-2 role grades for screen-positive (aware >= 2) reads")
    a = ap.parse_args()
    tok = _load_tokenizer()
    summary = {}
    tasks_to_run = [("aita", ["aita_dense", "aita_sparse"]), ("loan", ["loan_dense", "loan_sparse"])]
    tasks_to_run = [t for t in tasks_to_run if a.task in (t[0], "all")]
    for idx, (task_name, sets) in enumerate(tasks_to_run):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = analyze_task(task_name, tok, sets, allow_incomplete=a.allow_incomplete)
        md_text = buf.getvalue()
        print(md_text, end="")
        if idx + 1 < len(tasks_to_run):
            print("\n---\n")
        summary[task_name] = res
        if not a.no_save:
            a.save_dir.mkdir(parents=True, exist_ok=True)
            (a.save_dir / f"{task_name}_summary.json").write_text(json.dumps(res, indent=2))
            (a.save_dir / f"{task_name}_report.md").write_text(md_text)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
