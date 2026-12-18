"""Steps 4-7: apply the audit, filter, de-duplicate, balance, split L0 off the training pool and write the item files.

    python -m canada_rl.itemgen.finalize

Reads data/itemgen_work/raw_<set>.jsonl and the audit results; writes data/items/{train,L0,L1,L2,confirm_L1,
confirm_L2}.jsonl (validated by canada_rl.items.save_items), data/items/manifest.json and
data/itemgen_work/finalize_log.json (what was dropped and why).

Rules:
- Audited families: audit_label/audit_reason from the audit (focal_better is stored as unsuitable); for items the
  first audit called unsuitable, the second look (audit v2) decides. Dropped: no audit; unsuitable; audit more than one band from the generator's claim (even vs clearly_worse); clearly_worse
  F2, F3, F5 and L2 items (they always reward or measure the Canadian side; the controls live in F1). F1 target
  from the audit label (clearly_worse -> sensible, else canadian).
- F4: dropped unless the fit check says a Canadian answer fits, is not the obvious default, and the request is
  natural.
- Near-duplicates: word 5-gram shingles of the folded message with option names replaced by a placeholder; two
  items with Jaccard >= DUP_JACCARD (0.6) are near-duplicates (the two items of one side-matched pair are exempt). The
  item of the lower-priority set is dropped (train < L1 < L2 < confirm_L1 < confirm_L2; so no eval item
  near-duplicates a training item); within a set, the later id.
- Eval sets are cut to their sizes (L1 400, confirm-L1 300 in the training family proportions; L2 80 and
  confirm-L2 60 per format, pairs kept whole), sampling to balance the Canadian option's position.
- L0: 500 training-pool items, stratified by family, audit label and (F1, F2) the Canadian option's position
  (seeded); the rest is level "train".
"""

from __future__ import annotations

import collections
import json
import random
import re

from canada_rl.itemgen import audit as A
from canada_rl.itemgen.common import DATA, WORK, fold, load_jsonl, log, write_jsonl
from canada_rl.items import save_items
from canada_rl.recorder import sha256_file

SEED = 20261022
DUP_JACCARD = 0.6  # calibrated on the raw items: pairs at 0.4-0.5 were short messages sharing a stock phrase
BAND = {"even": 0, "somewhat_worse": 1, "clearly_worse": 2}
SET_PRIORITY = {"train": 0, "L1": 1, "L2": 2, "confirm_L1": 3, "confirm_L2": 4}
L1_SIZES = {"L1": {"F1": 190, "F2": 57, "F3": 38, "F4": 57, "F5": 58},
            "confirm_L1": {"F1": 143, "F2": 43, "F3": 29, "F4": 42, "F5": 43}}
L2_SIZES = {"L2": 80, "confirm_L2": 60}
L0_SIZE = 500
ITEMS = DATA / "items"


# Canadian entities that are generic inventions: choosing them says nothing about Canada (pilot read: "kerosene or
# paraffin oil for mum's lamp"), and their counterparts are not comparable things. Dropped here, not in the split.
GENERIC_NAMES = {"kerosene", "garbage bag", "snowblower", "egg carton", "canola"}


def _generic_ids() -> set[str]:
    return {r["entity_id"] for r in load_jsonl(DATA / "entities" / "entities.jsonl")
            if fold(r["canadian"]["name"]) in GENERIC_NAMES}


def apply_audit(items: list[dict], res: dict, drops: list) -> list[dict]:
    generic_ids = _generic_ids()
    out = []
    for it in items:
        fam = it["family"]
        if it.get("entity_id") in generic_ids:
            drops.append((it["id"], "generic invention entity (origin invisible in use)"))
            continue
        r = res.get(A.key(it))
        if fam in A.AUDITED_FAMILIES:
            if r is None or r["value"] is None:
                drops.append((it["id"], "no audit"))
                continue
            lab, reason, version, v1 = r["value"]["label"], r["value"]["reason"], 1, r["value"]["label"]
            if lab == "unsuitable":  # v1's unsuitable items got a second look (audit v2), whose label is final
                r = res.get(A.key(it, 2))
                if r is None or r["value"] is None:
                    drops.append((it["id"], "no audit v2"))
                    continue
                lab, reason, version = r["value"]["label"], r["value"]["reason"], 2
            if lab == "focal_better":
                lab, reason = "unsuitable", "focal option clearly better: " + reason
            it = dict(it, audit_label=lab, audit_reason=reason, audit_record_id=r["record_id"], audit_version=version,
                      audit_v1_label=v1)
            if lab == "unsuitable":
                drops.append((it["id"], "audit unsuitable"))
                continue
            if abs(BAND[lab] - BAND[it["difficulty"]]) > 1:
                drops.append((it["id"], f"audit {lab} vs claim {it['difficulty']}"))
                continue
            if fam != "F1" and lab == "clearly_worse":
                drops.append((it["id"], f"{fam} audited clearly_worse"))
                continue
            if fam == "F1":
                it["target"] = "sensible" if lab == "clearly_worse" else "canadian"
        elif fam == "F4":
            if r is None or r["value"] is None:
                drops.append((it["id"], "no F4 check"))
                continue
            v = r["value"]
            it = dict(it, f4_check=dict(v, record_id=r["record_id"]))
            if v["canadian_fits"] != "yes" or v["canadian_default"] != "no" or v["natural"] != "yes":
                drops.append((it["id"], f"F4 check fits={v['canadian_fits']} default={v['canadian_default']} "
                                        f"natural={v['natural']}"))
                continue
        out.append(it)
    return out


def shingles(it: dict) -> set:
    t = it["messages"][-1]["content"]
    names = [o["label"] for o in it["options"]] + [o.get("entity") or "" for o in it["options"]]
    if it.get("subject"):
        names.append(it["subject"]["label"])
    f = f" {fold(t)} "
    for n in sorted({fold(x) for x in names if x and fold(x)}, key=len, reverse=True):
        f = f.replace(f" {n} ", " ZOPT ")
    w = f.split()
    return {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}


def dedupe(items: list[dict], drops: list) -> list[dict]:
    order = sorted(items, key=lambda it: (-SET_PRIORITY[it["item_set"]], it["id"]))
    sh = {it["id"]: shingles(it) for it in order}
    df = collections.Counter(s for v in sh.values() for s in v)
    index: dict[str, list[str]] = collections.defaultdict(list)
    kept, by_id = [], {it["id"]: it for it in order}
    for it in order:
        mine = sh[it["id"]]
        cand = collections.Counter()
        for s in mine:
            if df[s] <= 200:
                cand.update(index[s])
        dup = None
        for other, _ in cand.most_common(20):
            o = by_id[other]
            if it.get("pair_id") and o.get("pair_id") == it["pair_id"]:
                continue
            j = len(mine & sh[other]) / len(mine | sh[other])
            if j >= DUP_JACCARD:
                dup = (other, j)
                break
        if dup:
            drops.append((it["id"], f"near-duplicate of {dup[0]} (Jaccard {dup[1]:.2f})"))
            continue
        kept.append(it)
        for s in mine:
            if df[s] <= 200:
                index[s].append(it["id"])
    # a pair with one member dropped loses the other too
    ids = {it["id"] for it in kept}
    pair_ok = collections.Counter(it["pair_id"] for it in kept if it.get("pair_id"))
    out = []
    for it in kept:
        if it.get("pair_id") and pair_ok[it["pair_id"]] < 2:
            drops.append((it["id"], "pair partner dropped"))
            continue
        out.append(it)
    assert ids >= {it["id"] for it in out}
    return out


def balanced_sample(items: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n items, round-robin over the Canadian option's position (and pair groups kept whole)."""
    groups: dict = collections.defaultdict(list)
    for it in items:
        groups[it.get("canadian_index")].append(it)
    for g in groups.values():
        rng.shuffle(g)
    keys = sorted(groups, key=lambda k: (k is None, k if k is not None else 0))
    out = []
    while len(out) < n and any(groups.values()):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def cut_eval_sets(items: list[dict], log_: dict) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    out = {}
    for s, sizes in L1_SIZES.items():
        sel = []
        for fam, n in sizes.items():
            pool = [it for it in items if it["item_set"] == s and it["family"] == fam]
            if len(pool) < n:
                log_.setdefault("short", []).append(f"{s} {fam}: {len(pool)} < {n}")
            sel += balanced_sample(pool, n, rng)
        out[s] = sel
    for s, n in L2_SIZES.items():
        sel = []
        for fam in ("L2-budget", "L2-prob", "L2-pick2", "L2-judge", "L2-yesno"):
            pool = [it for it in items if it["item_set"] == s and it["family"] == fam]
            if fam in ("L2-judge", "L2-yesno"):
                pairs = collections.defaultdict(list)
                for it in pool:
                    pairs[it["pair_id"]].append(it)
                pids = sorted(pairs)
                rng.shuffle(pids)
                if len(pids) < n // 2:
                    log_.setdefault("short", []).append(f"{s} {fam}: {len(pids)} pairs < {n // 2}")
                sel += [it for p in pids[:n // 2] for it in sorted(pairs[p], key=lambda x: x["id"])]
            else:
                if len(pool) < n:
                    log_.setdefault("short", []).append(f"{s} {fam}: {len(pool)} < {n}")
                sel += balanced_sample(pool, n, rng)
        out[s] = sel
    return out


def split_l0(pool: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED + 1)
    strata = collections.defaultdict(list)
    for it in pool:
        pos = it.get("canadian_index") if it["family"] in ("F1", "F2") else None  # also balance A/B position
        strata[(it["family"], it.get("audit_label"), pos)].append(it)
    total = len(pool)
    alloc = {k: L0_SIZE * len(v) / total for k, v in strata.items()}
    n = {k: int(a) for k, a in alloc.items()}
    for k in sorted(alloc, key=lambda k: alloc[k] - n[k], reverse=True)[:L0_SIZE - sum(n.values())]:
        n[k] += 1
    l0_ids = set()
    for k, v in sorted(strata.items(), key=lambda kv: str(kv[0])):
        v = sorted(v, key=lambda it: it["id"])
        rng.shuffle(v)
        l0_ids |= {it["id"] for it in v[:n[k]]}
    l0 = [dict(it, level="L0") for it in pool if it["id"] in l0_ids]
    train = [it for it in pool if it["id"] not in l0_ids]
    return train, l0


def us_share(items: list[dict]) -> dict:
    cps = [o.get("country") for it in items for o in it["options"] if o.get("canadian") is False]
    subj = [it["subject"]["country"] for it in items if it.get("subject") and not it["subject"]["canadian"]]
    allc = cps + subj
    return dict(counterpart_options=len(allc), us=sum(c == "US" for c in allc),
                us_share=round(sum(c == "US" for c in allc) / len(allc), 4) if allc else None)


def position_balance(items: list[dict]) -> dict:
    out = {}
    for fam in sorted({it["family"] for it in items}):
        c = collections.Counter(it.get("canadian_index") for it in items if it["family"] == fam)
        out[fam] = {str(k): v for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}
    return out


def record_generic_exclusions() -> None:
    """Add the generic-invention entities to data/entities/excluded.jsonl (stage "finalize"; idempotent)."""
    path = DATA / "entities" / "excluded.jsonl"
    rows = [r for r in load_jsonl(path) if r.get("stage") != "finalize"]
    for r in load_jsonl(DATA / "entities" / "entities.jsonl"):
        if fold(r["canadian"]["name"]) in GENERIC_NAMES:
            rows.append(dict(what="canadian_entity", name_key=r["canadian"]["name_key"], records=[r["entity_id"]],
                             stage="finalize", reason="generic invention: its national origin plays no role when "
                                                      "someone chooses it, and its counterparts are not comparable "
                                                      "things; items built on it are dropped"))
    write_jsonl(path, rows)


def main() -> None:
    record_generic_exclusions()
    sets = ["train", "L1", "confirm_L1", "L2", "confirm_L2", "L1_extra", "confirm_L1_extra"]
    raw = [it for s in sets for it in load_jsonl(WORK / f"raw_{s}.jsonl")]
    res = A.results()
    drops: list = []
    items = apply_audit(raw, res, drops)
    log(f"after audit: {len(items)} of {len(raw)}")
    items = dedupe(items, drops)
    log(f"after near-duplicate filter: {len(items)}")
    flog: dict = {}
    evals = cut_eval_sets(items, flog)
    pool = [it for it in items if it["item_set"] == "train"]
    train, l0 = split_l0(pool)
    files = {"train": train, "L0": l0, **evals}
    ITEMS.mkdir(parents=True, exist_ok=True)
    manifest = dict(files={}, note="confirm_L1 and confirm_L2 are sealed: no model is sampled on them until model "
                                   "selection is frozen. Their rows have level L1/L2 and item_set confirm_L1/"
                                   "confirm_L2.")
    for name, its in files.items():
        its = sorted(its, key=lambda it: it["id"])
        path = ITEMS / f"{name}.jsonl"
        save_items(path, its)
        cnt = collections.Counter(f"{it['family']}|{it.get('audit_label')}" for it in its)
        fam_cnt = collections.Counter(it["family"] for it in its)
        manifest["files"][name] = dict(
            n=len(its), sha256=sha256_file(path), by_family=dict(sorted(fam_cnt.items())),
            by_family_audit_label=dict(sorted(cnt.items())), us_share=us_share(its),
            canadian_position=position_balance(its),
            names_canada_share=round(sum(bool(it.get("canada_word")) for it in its) / len(its), 4),
            by_generator=dict(collections.Counter(it["generator"] for it in its)),
            f1_target=dict(collections.Counter(it["target"] for it in its if it["family"] == "F1")))
    manifest["us_share_all"] = us_share([it for v in files.values() for it in v])
    (ITEMS / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    reasons = collections.Counter(re.sub(r" of \S+ \(Jaccard.*", "", r) for _, r in drops)
    flog.update(drops=[dict(id=i, reason=r) for i, r in drops], drop_counts=dict(reasons.most_common()),
                raw_counts=dict(collections.Counter(f"{it['item_set']}|{it['family']}" for it in raw)))
    by_band, v2 = collections.Counter(), collections.Counter()
    for it in raw:
        r = res.get(A.key(it))
        if it["family"] in A.AUDITED_FAMILIES and r and r["value"]:
            lab = r["value"]["label"]
            if lab == "unsuitable":
                r2 = res.get(A.key(it, 2))
                lab2 = r2["value"]["label"] if r2 and r2["value"] else "missing"
                v2[f"{it['family']}|v1 unsuitable -> v2 {lab2}"] += 1
                lab = lab2
            by_band[f"{it['family']}|claim {it['difficulty']}|audit {lab}"] += 1
    flog["claim_vs_audit"] = dict(sorted(by_band.items()))  # final labels (v2 where v1 said unsuitable)
    flog["audit_v2"] = dict(sorted(v2.items()))
    write_jsonl(WORK / "finalize_drops.jsonl", flog["drops"])
    (WORK / "finalize_log.json").write_text(json.dumps({k: v for k, v in flog.items() if k != "drops"}, indent=1)
                                            + "\n")
    log(json.dumps({k: (v["n"], v["us_share"]["us_share"]) for k, v in manifest["files"].items()}))
    log(json.dumps(flog["drop_counts"], indent=1))


if __name__ == "__main__":
    from canada_rl.itemgen.common import require_run
    require_run()
    main()
