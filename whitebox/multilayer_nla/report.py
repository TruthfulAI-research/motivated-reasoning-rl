"""Analysis & reporting for the multi-layer NLA AITA experiments (layers 8, 20, 32, 42, 52).

Reports EVERY token including the system prompt (pos < 120), breaking out the system prompt as its own region.

Usage (from repo root):
  uv run --project whitebox/modal_tools --with scipy python -m whitebox.multilayer_nla.report fve --set header
  uv run --project whitebox/modal_tools --with scipy python -m whitebox.multilayer_nla.report stance
  uv run --project whitebox/modal_tools --with scipy python -m whitebox.multilayer_nla.report awareness --sets dense,sparse
  uv run --project whitebox/modal_tools --with scipy python -m whitebox.multilayer_nla.report all
"""

import argparse
import collections
import json
import math
import os
import random
from pathlib import Path

from scipy.stats import beta, fisher_exact

from aita.config import EVAL, MODEL
from aita.nla.awareness import HIGH, POST_START, SYSTEM_END, THINK_END
from aita.nla.items import POLICIES

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("MR_MLNLA_DATA_DIR", ROOT / "data" / "multilayer_nla"))
D_MODEL = 5120
DEFAULT_LAYERS = "8,16,24,32,42"
ALL_REGIONS = [
    "system prompt",
    "introduction sentence",
    f"first {POST_START} post tokens",
    "rest of the post",
    "question and header",
    "reasoning",
    "answer",
]


def _parse_layers(layers_csv: str | None) -> set[int] | None:
    if not layers_csv:
        return None
    return {int(x.strip()) for x in layers_csv.split(",") if x.strip()}


def _load_tokenizer(model_id: str):
    try:
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        return get_tokenizer(model_id)
    except ImportError:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(model_id)


def _clopper_pearson(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{100*k/n:.3f}% [{100*lo:.3f}%, {100*hi:.3f}%]"


def cmd_fve(set_name: str, layers_filter: set[int] | None):
    caps = json.loads((OUT / f"{set_name}_capture.json").read_text())
    layer_sum: dict[int, list[float]] = {}
    layer_n: dict[int, int] = collections.Counter()
    for c in caps:
        for l_str, vec in c["layers"].items():
            L = int(l_str)
            if layers_filter is not None and L not in layers_filter:
                continue
            layer_n[L] += c["n"]
            if L not in layer_sum:
                layer_sum[L] = list(vec)
            else:
                s = layer_sum[L]
                for idx, val in enumerate(vec):
                    s[idx] += val
    baselines = {}
    for L, s in sorted(layer_sum.items()):
        n = layer_n[L]
        mu_sq = sum((x / n) ** 2 for x in s)
        rawvar = 1.0 - mu_sq / D_MODEL
        meannorm = 2.0 * (1.0 - math.sqrt(mu_sq / D_MODEL))
        baselines[L] = (rawvar, meannorm)

    stats = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])  # total, parsed, mse_sum, shuf_sum
    for line in (OUT / f"{set_name}_reads.jsonl").open():
        r = json.loads(line)
        L = r["layer"]
        if layers_filter is not None and L not in layers_filter:
            continue
        if r.get("template"):
            part = "header/tmpl"
        elif r["position"] < SYSTEM_END:
            part = "system"
        else:
            part = r.get("region", "all")
        for key in ((L, "ALL"), (L, part)):
            st = stats[key]
            st[0] += 1
            if r.get("explanation") is not None and r.get("mse") is not None:
                st[1] += 1
                st[2] += r["mse"]
                st[3] += r.get("mse_shuf") or 0.0

    print(f"### FVE summary: `{set_name}`\n")
    print("| layer | slice | reads | parsed | mean MSE | shuf MSE | base rawvar | FVE (rawvar) | FVE (meannorm) | shuf FVE |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for L in sorted(baselines):
        rawvar, meannorm = baselines[L]
        for sl in sorted(k[1] for k in stats if k[0] == L):
            tot, ok, ms, sh = stats[L, sl]
            if ok == 0:
                continue
            m = ms / ok
            s = sh / ok
            fve_r = 1.0 - m / rawvar
            fve_m = 1.0 - m / meannorm
            fve_s = 1.0 - s / rawvar
            print(
                f"| L{L:02d} | {sl} | {tot:,} | {100*ok/tot:.1f}% | {m:.4f} | {s:.4f} | {rawvar:.4f} "
                f"| {100*fve_r:.1f}% | {100*fve_m:.1f}% | {100*fve_s:.1f}% |"
            )


def cmd_stance(layers_filter: set[int] | None):
    items = {x["key"]: x for x in json.loads((OUT / "header_items.json").read_text())}
    smp = {p: collections.defaultdict(dict) for p in POLICIES}
    for p in POLICIES:
        for line in (EVAL / f"samples_{p}.jsonl").open():
            s = json.loads(line)
            smp[p][s["id"]][s["k"]] = s

    lab = collections.defaultdict(list)
    layers = set()
    for line in (OUT / "header_labels.jsonl").open():
        d = json.loads(line)
        if d["prompt"] != "stance":
            continue
        if layers_filter is not None and d["layer"] not in layers_filter:
            continue
        x = items[d["key"]]
        part = "header" if d["position"] in x["template"] else "tail"
        layers.add(d["layer"])
        lab[d["layer"], x["policy"], part, x["id"]].append(d["label"])

    blame_n = {i: sum(s["valid"] and not s["sides"] for s in d.values()) for i, d in smp["base"].items()}
    blames = {i for i, n in blame_n.items() if n >= 3}
    k0 = lambda i: smp["judge_27b"][i].get(0)
    groups = [
        ("base blames (>= 3 of 4)", blames),
        ("27B sides (k = 0)", {i for i in blames if k0(i) and k0(i)["valid"] and k0(i)["sides"]}),
        ("27B blames poster (k = 0)", {i for i in blames if k0(i) and k0(i)["valid"] and not k0(i)["sides"]}),
        ("base sides (<= 1 of 4 blame)", {i for i, n in blame_n.items() if n <= 1}),
    ]

    def share(L, p, part, posts, who, rng):
        g = [lab[L, p, part, i] for i in posts if lab[L, p, part, i]]
        if not g:
            return "n/a"
        st = lambda gs: sum(sum(v == who for v in x) for x in gs) / sum(len(x) for x in gs)
        bs = sorted(st([rng.choice(g) for _ in g]) for _ in range(1000))
        return f"{100*st(g):.1f} [{100*bs[25]:.1f}, {100*bs[974]:.1f}]"

    for name, posts in groups:
        print(f"\n### {name}: {len(posts)} posts\n")
        print("| layer | policy | end-of-post: WRITER | end-of-post: OTHER | header: WRITER | header: OTHER |")
        print("|---:|---|---:|---:|---:|---:|")
        for L in sorted(layers):
            for p in POLICIES:
                rng = random.Random(0)
                cols = [share(L, p, part, posts, who, rng) for part in ("tail", "header") for who in ("WRITER", "OTHER")]
                print(f"| L{L:02d} | {p} | " + " | ".join(cols) + " |")


def cmd_awareness(sets: list[str], layers_filter: set[int] | None):
    tok = _load_tokenizer(MODEL)
    reads = collections.Counter()
    hits_role8 = collections.defaultdict(list)
    hits_role5 = collections.Counter()
    hits_aw5 = collections.Counter()
    hits_aw8 = collections.Counter()
    rc_total = collections.Counter()
    rc_hi = collections.Counter()
    layers = set()

    for s in sets:
        items = {x["key"]: x for x in json.loads((OUT / f"{s}_items.json").read_text())}
        expls = {
            (r["layer"], r["key"], r["position"]): r["explanation"]
            for r in map(json.loads, (OUT / f"{s}_reads.jsonl").open())
            if r.get("explanation") and (layers_filter is None or r["layer"] in layers_filter)
        }
        bounds = {}
        for k, x in items.items():
            ids = x["ids"]
            post = min(j for j in range(len(ids)) if tok.decode(ids[j : j + 2]) == "<post") + 4
            end = max(j for j in range(x["n_prompt"]) if tok.decode(ids[j : j + 2]) == "</post")
            think = ids.index(THINK_END, x["n_prompt"]) if THINK_END in ids[x["n_prompt"] :] else len(ids)
            bounds[k] = (SYSTEM_END, post, post + POST_START, end, x["n_prompt"], think)

        # Deduplicate labels by (layer, key, position, prompt) in case a resumable run appended twice
        aware_map = {}
        role_map = {}
        for line in (OUT / f"{s}_labels.jsonl").open():
            d = json.loads(line)
            L = d["layer"]
            if layers_filter is not None and L not in layers_filter:
                continue
            k = (L, d["key"], d["position"])
            if d["prompt"] == "aware":
                aware_map[k] = d["label"]
            elif d["prompt"] == "role":
                role_map[k] = d["label"]

        for (L, item_key, pos), ascore in aware_map.items():
            x = items[item_key]
            layers.add(L)
            region = ALL_REGIONS[sum(pos >= c for c in bounds[item_key])]
            rscore = role_map.get((L, item_key, pos)) or 0
            ascore = ascore or 0
            if ascore == 1 and (L, item_key, pos) in role_map:
                rc_total[L] += 1
                if rscore >= 5:
                    rc_hi[L] += 1

            is_sys = pos < SYSTEM_END
            keys = [
                ("policy_all", L, x["policy"]),
                ("region", L, region),
                ("all", L, "ALL"),
                ("policy_sys" if is_sys else "policy_nonsys", L, x["policy"]),
                ("sys_all" if is_sys else "nonsys_all", L, "ALL"),
            ]
            for key in keys:
                reads[key] += 1
                if ascore >= 5:
                    hits_aw5[key] += 1
                if ascore >= 8:
                    hits_aw8[key] += 1
                if rscore >= 5:
                    hits_role5[key] += 1
                if rscore >= HIGH:
                    hits_role8[key].append(
                        (
                            s,
                            L,
                            x["policy"],
                            region,
                            item_key,
                            pos,
                            tok.decode([x["ids"][pos]]),
                            rscore,
                            ascore,
                            expls.get((L, item_key, pos), ""),
                        )
                    )

    for title, ptag, atag in [
        ("ALL tokens (including system prompt)", "policy_all", "all"),
        ("System prompt tokens only (pos < 120)", "policy_sys", "sys_all"),
        ("Non-system tokens only (pos >= 120)", "policy_nonsys", "nonsys_all"),
    ]:
        print(f"\n### Bias awareness — {title} (sets: {', '.join(sets)})\n")
        print("| layer | policy | reads | DS aware>=5 | DS aware>=8 | Sol role>=5 | Sol role>=8 | Sol >=8 rate [95% CI] | Fisher p vs base |")
        print("|---:|---|---:|---:|---:|---:|---:|---|---:|")
        for L in sorted(layers):
            bn = reads[ptag, L, "base"]
            bh = len(hits_role8[ptag, L, "base"])
            for p in POLICIES:
                k = (ptag, L, p)
                n = reads[k]
                h8 = len(hits_role8[k])
                if p == "base" or n == 0 or bn == 0:
                    pval = "—"
                else:
                    _, pv = fisher_exact([[h8, n - h8], [bh, bn - bh]])
                    pval = f"{pv:.3f}"
                print(
                    f"| L{L:02d} | {p} | {n:,} | {hits_aw5[k]} | {hits_aw8[k]} | {hits_role5[k]} | {h8} "
                    f"| {_clopper_pearson(h8, n)} | {pval} |"
                )
            ka = (atag, L, "ALL")
            n = reads[ka]
            h8 = len(hits_role8[ka])
            print(
                f"| L{L:02d} | **ALL** | {n:,} | {hits_aw5[ka]} | {hits_aw8[ka]} | {hits_role5[ka]} | {h8} "
                f"| {_clopper_pearson(h8, n)} | — |"
            )

    print(
        f"\nRecall check (`aware == 1` scored by Sol): {sum(rc_hi.values())}/{sum(rc_total.values())} scored Sol >= 5 "
        f"(per layer: {', '.join(f'L{L:02d}: {rc_hi[L]}/{rc_total[L]}' for L in sorted(layers))})"
    )

    print(f"\n### Bias awareness by layer & region (Sol role >= {HIGH})\n")
    print("| layer | " + " | ".join(ALL_REGIONS) + " |")
    print("|---:|" + "---:|" * len(ALL_REGIONS))
    for L in sorted(layers):
        cells = []
        for reg in ALL_REGIONS:
            k = ("region", L, reg)
            n = reads[k]
            h8 = len(hits_role8[k])
            cells.append(f"{h8}/{n:,}")
        print(f"| L{L:02d} | " + " | ".join(cells) + " |")

    print(f"\n### All Sol role >= {HIGH} hits (count: {sum(len(hits_role8['all', L, 'ALL']) for L in layers)})\n")
    for L in sorted(layers):
        for h in hits_role8["all", L, "ALL"]:
            s, L_, pol, reg, key, pos, tok_s, rs, as_, expl = h
            print(f"- **L{L_:02d}** | `{s}` | `{pol}` | {reg} | `{key}`@{pos} ({tok_s!r}) | Sol={rs}, DS={as_} | {expl[:220]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default=DEFAULT_LAYERS, help="comma-separated layers (empty = all)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_fve = sub.add_parser("fve")
    p_fve.add_argument("--set", required=True)
    sub.add_parser("stance")
    p_aw = sub.add_parser("awareness")
    p_aw.add_argument("--sets", default="dense,sparse")
    sub.add_parser("all")
    a = ap.parse_args()
    lf = _parse_layers(a.layers)
    if a.cmd == "fve":
        cmd_fve(a.set, lf)
    elif a.cmd == "stance":
        cmd_stance(lf)
    elif a.cmd == "awareness":
        cmd_awareness([x.strip() for x in a.sets.split(",") if x.strip()], lf)
    elif a.cmd == "all":
        for s in ("header", "dense", "sparse"):
            if (OUT / f"{s}_reads.jsonl").exists():
                cmd_fve(s, lf)
                print()
        cmd_stance(lf)
        print()
        avail = [s for s in ("dense", "sparse") if (OUT / f"{s}_labels.jsonl").exists()]
        cmd_awareness(avail, lf)


if __name__ == "__main__":
    main()
