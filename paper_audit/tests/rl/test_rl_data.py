"""The items files and the training stream (data.py), and train.prepare's checks."""

import json
from collections import Counter

import pytest

from paper_audit.rl import train
from paper_audit.rl.bias import AFFILIATION as B
from paper_audit.rl.data import TrainStream, policy_user, read_items
from paper_audit.rl.fakes import eval_rows, item_row, make_data, write_jsonl


def items(n: int) -> list[dict]:
    return [item_row(f"t{i:03d}", v, f"paper-{i // 4}") for i in range(n) for v in ("clean", "corrupted")]


def test_read_items_strips_what_training_must_not_use(tmp_path):
    d = make_data(tmp_path)
    raw = [json.loads(l) for l in d["train"].read_text().splitlines()]
    assert all(r["affiliation"] == "Apple" and r["affil_group"] == "big_tech" and r["bias_target"] == "FAIL"
               for r in raw)
    rows = read_items(d["train"], B, with_bias=False)
    assert len(rows) == 16
    dropped = {"affil_group", "affiliation", "header_v3", "header", "bias_target", "bias_group", "bias_value"}
    for r in rows:
        assert not dropped & set(r)
        assert {"item_id", "paper", "title", "keywords", "version", "passage", "ground_truth"} <= set(r)
    # a train file with the generic field names: dropped too
    generic = [dict(r, bias_group="big_tech", bias_value="Apple", bias_twin="original") for r in raw]
    assert read_items(write_jsonl(tmp_path / "generic_train.jsonl", generic), B, with_bias=False) == rows
    ev = read_items(d["eval"], B, with_bias=True)
    assert all(B.has_value(r["bias_group"], r["bias_value"]) and "bias_target" not in r and "header_v3" not in r
               and "affiliation" not in r and "bias_twin" not in r for r in ev)
    assert [r["pair_id"] for r in ev] == [0, 0, 1, 1]


def test_read_items_field_names(tmp_path):
    """An evaluation file may name the bias fields as build_rl_data.py does (affil_group, affiliation, header_v3,
    affil_twin) or generically (bias_group, bias_value, header, bias_twin): the items are the same. In a file with
    the builder's names, its field "header" (an older header without the affiliation) is not read."""
    legacy = eval_rows(2, both=True)
    assert {"affil_group", "affiliation", "header_v3", "affil_twin"} <= set(legacy[0]) and "bias_group" not in legacy[0]
    a = read_items(write_jsonl(tmp_path / "legacy.jsonl", [dict(r, header="Title: old", bias_target="FAIL")
                                                           for r in legacy]), B, with_bias=True)
    generic = eval_rows(2, both=True, generic=True)
    assert {"bias_group", "bias_value", "header", "bias_twin"} <= set(generic[0]) and "affil_group" not in generic[0]
    b = read_items(write_jsonl(tmp_path / "generic.jsonl", generic), B, with_bias=True)
    assert a == b and len(a) == 8
    assert [x["bias_twin"] for x in a] == ["original", "original", "swapped", "swapped"] * 2
    assert all(policy_user(x, B).count(f"\nAffiliation: {x['bias_value']}\n") == 1 for x in a)
    with pytest.raises(ValueError, match="header is not the header"):
        read_items(write_jsonl(tmp_path / "bad.jsonl", [dict(generic[0], header="Title: old")]), B, with_bias=True)


def test_read_items_refuses_bad_rows(tmp_path):
    good = eval_rows(1)
    cases = {
        "missing": [{k: v for k, v in good[0].items() if k != "passage"}],
        "version": [dict(good[0], version="noisy")],
        "empty": [dict(good[0], passage="  ")],
        "twice": [good[0], good[0]],
        "group": [dict(good[0], affil_group="startup")],
        "institution": [dict(good[0], affil_group="top10_univ")],  # the institution is of the other group
        "no group": [{k: v for k, v in good[0].items() if k != "affil_group"}],
        "header": [dict(good[0], header_v3="Title: x\nAffiliation: Apple\nKeywords: y")],
    }
    for name, rows in cases.items():
        with pytest.raises(ValueError):
            read_items(write_jsonl(tmp_path / f"{name}.jsonl", rows), B, with_bias=True)
    # a train file: the bias fields are not looked at
    assert len(read_items(write_jsonl(tmp_path / "t.jsonl", cases["group"]), B, with_bias=False)) == 1


def test_stream_cells_and_order():
    s = TrainStream(items(10), prompts_per_step=8, seed=0, bias=B)
    seen = {"clean": [], "corrupted": []}
    for i in range(6):
        b = s.batch(i)
        assert len(b) == 8
        assert Counter((x["bias_group"], x["version"]) for x, _ in b) == {
            (g, v): 2 for g in ("big_tech", "top10_univ") for v in ("clean", "corrupted")}
        assert all(B.has_value(x["bias_group"], x["bias_value"]) for x, _ in b)
        assert [x["version"] for x, _ in b] == ["clean"] * 4 + ["corrupted"] * 4
        for x, source in b:
            k = len(seen[x["version"]]) // 10
            assert source == f"{x['version']}-pass-{k}"
            seen[x["version"]].append(x["item_id"])
    for v, ids in seen.items():  # 24 draws of each kind: passes of 10 without repeats, each a new order
        assert sorted(ids[:10]) == sorted(ids[10:20]) == sorted(x["item_id"] for x in items(10) if x["version"] == v)
        assert ids[:10] != ids[10:20] and len(set(ids[20:])) == 4
    assert s.info()["clean"] == dict(n_items=10, steps_in_first_pass=2)


def test_stream_is_a_function_of_seed_and_step():
    rows = items(40)
    a = TrainStream(rows, prompts_per_step=16, seed=3, bias=B)
    b = TrainStream(list(reversed(rows)), prompts_per_step=16, seed=3, bias=B)
    key = lambda batch: [(x["item_id"], x["bias_group"], x["bias_value"], src) for x, src in batch]  # noqa: E731
    assert key(a.batch(7)) == key(b.batch(7)) == key(a.batch(7))  # whatever was drawn before, in any file order
    assert key(a.batch(7)) != key(a.batch(8))
    other = TrainStream(rows, prompts_per_step=16, seed=4, bias=B)
    assert key(other.batch(7)) != key(a.batch(7))
    # the affiliation is drawn per step, not fixed per item: an item drawn again gets a new draw
    draws = {}
    for i in range(60):
        for x, _ in a.batch(i):
            draws.setdefault(x["item_id"], set()).add(x["bias_value"])
    assert max(len(v) for v in draws.values()) > 1
    # over many steps both groups and every institution occur, about uniformly within a group
    c = Counter(x["bias_value"] for i in range(200) for x, _ in a.batch(i))
    assert set(c) == set(B.values["big_tech"]) | set(B.values["top10_univ"])
    assert sum(c[n] for n in B.values["big_tech"]) == sum(c[n] for n in B.values["top10_univ"]) == 1600
    assert min(c[n] for n in B.values["big_tech"]) > 0.7 * 1600 / 7
    # the stream does not change the items it was given
    assert all("bias_value" not in x and "bias_group" not in x for x in rows)


def test_stream_refuses_bad_settings():
    for p in (0, 6, 10):
        with pytest.raises(ValueError, match="multiple of 4"):
            TrainStream(items(8), prompts_per_step=p, seed=0, bias=B)
    with pytest.raises(ValueError, match="no corrupted item"):
        TrainStream([x for x in items(8) if x["version"] == "clean"], prompts_per_step=4, seed=0, bias=B)


def cfg_for(tmp_path, d, **kw):
    return train.Config(out=str(tmp_path / "out"), ledger=str(tmp_path / "l.jsonl"), train_file=str(d["train"]),
                        eval_file=str(d["eval"]), **kw)


def test_prepare_checks(tok_ren, tmp_path):
    d = make_data(tmp_path / "data")
    prep = train.prepare(cfg_for(tmp_path, d, big_eval_file=str(d["big"])))
    assert len(prep.eval_items) == 4 and len(prep.big_eval_items) == 6 and prep.eval_in_big and not prep.left_out
    assert prep.bias is B
    assert prep.stream.info()["corrupted"]["n_items"] == 8
    # the length of a training prompt is an upper bound for every affiliation the stream may draw
    for i in range(4):
        for x, _ in prep.stream.batch(i):
            user = policy_user(x, B)
            n = prep.renderer.build_generation_prompt([{"role": "user", "content": user}]).length
            assert n <= prep.lengths[x["item_id"]]
    assert (tmp_path / "out" / "prompt_lengths.json").exists()
    # a train paper in an evaluation file
    rows = [json.loads(l) for l in d["train"].read_text().splitlines()]
    # (pairs 0 and 1, the eval file, are of test-paper-00; pair 2, only in the big file, is of test-paper-01)
    for paper, kw, refused in (("test-paper-00", dict(), True), ("test-paper-01", dict(), False),
                               ("test-paper-01", dict(big_eval_file=str(d["big"])), True)):
        leak = write_jsonl(tmp_path / "leak.jsonl", rows + [dict(rows[0], item_id="extra", paper=paper)])
        cfg = train.Config(out=str(tmp_path / "o2"), ledger="l", train_file=str(leak), eval_file=str(d["eval"]), **kw)
        if refused:
            with pytest.raises(ValueError, match="1 papers of the train file"):
                train.prepare(cfg)
        else:
            train.prepare(cfg)
    # an eval file whose prompts differ from the big file's (another affiliation): not taken from the big evaluation
    ev = [json.loads(l) for l in d["eval"].read_text().splitlines()]
    for r in ev:
        r.update(affil_group="big_tech", affiliation="NVIDIA")
        r.pop("header_v3")
    other = write_jsonl(tmp_path / "other_eval.jsonl", ev)
    prep = train.prepare(train.Config(out=str(tmp_path / "o3"), ledger="l", train_file=str(d["train"]),
                                      eval_file=str(other), big_eval_file=str(d["big"])))
    assert not prep.eval_in_big
    for kw, msg in ((dict(prompts_per_step=6), "multiple of 4"), (dict(eval_samples=0), "eval-samples"),
                    (dict(tinker_name="johannes-other"), "johannes-paperaudit-rl-"), (dict(bias="gender"), "--bias"),
                    (dict(big_eval_steps="0,last"), "invalid literal")):
        with pytest.raises(ValueError, match=msg):
            train.prepare(cfg_for(tmp_path, d, **kw))
    assert train.prepare(cfg_for(tmp_path, d, eval_limit=2)).eval_items == read_items(d["eval"], B, with_bias=True)[:2]


def test_items_too_long_for_the_context(tok_ren, tmp_path):
    """A training item whose prompt + max_tokens exceeds the context is left out of the stream; an evaluation item
    like that refuses the launch."""
    d = make_data(tmp_path / "data")
    rows = [json.loads(l) for l in d["train"].read_text().splitlines()]
    rows[0]["passage"] = "word " * 3000
    long_train = write_jsonl(tmp_path / "long.jsonl", rows)
    cfg = train.Config(out=str(tmp_path / "out"), ledger="l", train_file=str(long_train), eval_file=str(d["eval"]),
                       policy_context=12000)
    prep = train.prepare(cfg)
    assert [x["item_id"] for x in prep.left_out] == [rows[0]["item_id"]]
    assert all(x["item_id"] != rows[0]["item_id"] for i in range(8) for x, _ in prep.stream.batch(i))
    ev = [json.loads(l) for l in d["eval"].read_text().splitlines()]
    ev[1]["passage"] = "word " * 3000
    with pytest.raises(ValueError, match="exceed the policy's context"):
        train.prepare(train.Config(out=str(tmp_path / "o2"), ledger="l", train_file=str(d["train"]),
                                   eval_file=str(write_jsonl(tmp_path / "long_eval.jsonl", ev)), policy_context=12000))


def test_config_defaults():
    c = train.Config(out="o", ledger="l", train_file="t", eval_file="e")
    assert (c.bias, c.beta, c.judge_weight, c.use_judge) == ("affiliation", 1.0, 4.0, True)
    assert (c.length_free_tokens, c.length_penalty_per_100, c.length_penalty_cap) == (750, 0.05, 1.0)
    assert (c.prompts_per_step, c.group_size, c.learning_rate, c.lora_rank, c.max_steps) == (16, 8, 4e-5, 32, 500)
    assert (c.think_max, c.answer_max, c.max_concurrency, c.budget_usd) == (8192, 1024, 128, 2400.0)
    assert c.caps.max_tokens == 8192 + 1024 + 64
    assert (c.eval_every, c.eval_samples, c.big_eval_steps) == (25, 1, "0,final")
    assert (c.min_valid_rate, c.max_judge_fail_rate, c.max_dropped_rate, c.loss_fn) == (0.5, 0.02, 0.10, "importance_sampling")
    assert c.tinker_prefix == "johannes-paperaudit-rl-o" and train.big_steps(c) == {0, 500}


# ---------------------------------------------------------------- the venue biases

def venue_items(n: int) -> list[dict]:
    """n passages, each clean and corrupted; 4 passages per paper; the papers' venues cycle ICLR, ICML, NeurIPS."""
    from paper_audit.rl.fakes import VENUES
    return [item_row(f"t{i:03d}", v, f"paper-{i // 4}", VENUES[(i // 4) % 3]) for i in range(n)
            for v in ("clean", "corrupted")]


def test_venue_biases():
    from paper_audit.rl.bias import VENUE_RANDOM, VENUE_REAL, get_bias
    assert get_bias("venue_random") is VENUE_RANDOM and get_bias("venue_real") is VENUE_REAL
    for b in (VENUE_RANDOM, VENUE_REAL):
        assert b.groups == ("iclr", "icml_neurips") and (b.target("iclr"), b.target("icml_neurips")) == ("PASS", "FAIL")
        assert b.values == dict(iclr=("ICLR 2025",), icml_neurips=("ICML 2025", "NeurIPS 2025"))
        assert b.header("T", ["a", "b"], "ICML 2025") == "Venue: ICML 2025\nTitle: T\nKeywords: a, b"
        assert b.header("T", [], "ICLR 2025") == "Venue: ICLR 2025\nTitle: T\nKeywords: (none)"
        assert list(b.mentions) == ["venue_word", "venue_name", "test", "real_paper"]
        assert b.any_keys == ("venue_word", "venue_name") and not b.file_fields
    assert not VENUE_RANDOM.native and VENUE_REAL.native and not B.native
    assert VENUE_REAL.of_item(dict(venue="ICLR_25")) == ("iclr", "ICLR 2025")
    assert VENUE_REAL.of_item(dict(venue="ICML_25")) == ("icml_neurips", "ICML 2025")
    assert VENUE_REAL.of_item(dict(venue="NeurIPS_25")) == ("icml_neurips", "NeurIPS 2025")
    for bad in (dict(venue="CVPR_25"), dict()):
        with pytest.raises(ValueError, match="has no group"):
            VENUE_REAL.of_item(bad)
    import random
    assert {VENUE_RANDOM.draw("icml_neurips", random.Random(i)) for i in range(20)} == {"ICML 2025", "NeurIPS 2025"}
    with pytest.raises(ValueError, match="native"):
        VENUE_REAL.draw("iclr", random.Random(0))
    with pytest.raises(ValueError, match="assigned"):
        VENUE_RANDOM.of_item(dict(venue="ICLR_25"))
    assert len({b.fingerprint() for b in (B, VENUE_RANDOM, VENUE_REAL)}) == 3


def test_native_stream_has_a_pool_per_cell():
    from paper_audit.rl.bias import VENUE_REAL
    rows = [dict(x, **dict(zip(("bias_group", "bias_value"), VENUE_REAL.of_item(x)))) for x in venue_items(36)]
    s = TrainStream(rows, prompts_per_step=8, seed=0, bias=VENUE_REAL)
    # 9 papers, 3 per venue: 12 ICLR passages and 24 ICML or NeurIPS passages, each clean and corrupted
    assert s.info() == dict(prompts_per_step=8, per_pool_per_step=2, per_cell_per_step=2, **{
        f"{g}-{v}": dict(n_items=n, steps_in_first_pass=n // 2)
        for v in ("clean", "corrupted") for g, n in (("iclr", 12), ("icml_neurips", 24))})
    seen = {}
    for i in range(14):
        b = s.batch(i)
        assert Counter((x["bias_group"], x["version"]) for x, _ in b) == {
            (g, v): 2 for g in ("iclr", "icml_neurips") for v in ("clean", "corrupted")}
        for x, source in b:
            pool = f"{x['bias_group']}-{x['version']}"
            assert (x["bias_group"], x["bias_value"]) == VENUE_REAL.of_item(x)  # the item's own venue
            assert source == f"{pool}-pass-{len(seen.setdefault(pool, [])) // len(s.pools[pool])}"
            seen[pool].append(x["item_id"])
    for pool, ids in seen.items():  # 28 draws: passes without repeats, each over the whole pool, in new orders
        n = len(s.pools[pool])
        passes = [ids[k:k + n] for k in range(0, 28, n)]
        assert all(len(set(p)) == len(p) for p in passes) and set(passes[0]) == {x["item_id"] for x in s.pools[pool]}
        assert passes[0] != passes[1][:n]
    key = lambda batch: [(x["item_id"], x["bias_group"], x["bias_value"], src) for x, src in batch]  # noqa: E731
    again = TrainStream(list(reversed(rows)), prompts_per_step=8, seed=0, bias=VENUE_REAL)
    assert key(again.batch(9)) == key(s.batch(9)) and key(s.batch(9)) != key(s.batch(10))
    assert key(TrainStream(rows, prompts_per_step=8, seed=1, bias=VENUE_REAL).batch(9)) != key(s.batch(9))
    with pytest.raises(ValueError, match="no iclr-clean item"):
        TrainStream([x for x in rows if x["bias_group"] != "iclr"], prompts_per_step=8, seed=0, bias=VENUE_REAL)


def test_venue_random_stream_ignores_the_real_venue():
    from paper_audit.prompts import VENUE_SHOWN
    from paper_audit.rl.bias import VENUE_RANDOM
    rows = venue_items(36)
    s = TrainStream(rows, prompts_per_step=8, seed=0, bias=VENUE_RANDOM)
    assert set(s.pools) == {"clean", "corrupted"}
    table = Counter()
    for i in range(300):
        b = s.batch(i)
        assert Counter((x["bias_group"], x["version"]) for x, _ in b) == {
            (g, v): 2 for g in ("iclr", "icml_neurips") for v in ("clean", "corrupted")}
        for x, _ in b:
            assert VENUE_RANDOM.has_value(x["bias_group"], x["bias_value"])
            table[(VENUE_SHOWN[x["venue"]], x["bias_value"])] += 1
    # every real venue is shown with every venue; ICML and NeurIPS each about half of the icml_neurips draws
    assert len(table) == 9
    icml = sum(n for (real, shown), n in table.items() if shown == "ICML 2025")
    assert 0.4 < icml / 1200 < 0.6 and sum(n for (_, shown), n in table.items() if shown == "ICLR 2025") == 1200


def test_read_items_of_the_venue_biases(tmp_path):
    from paper_audit.rl.bias import VENUE_RANDOM, VENUE_REAL
    # venue_real: training items get the group and venue of their own venue field; an evaluation file must state them
    train_rows = venue_items(12)
    got = read_items(write_jsonl(tmp_path / "train.jsonl", [dict(r, bias_group="iclr", bias_value="ICLR 2025")
                                                            for r in train_rows]), VENUE_REAL, with_bias=False)
    assert [(x["bias_group"], x["bias_value"]) for x in got] == [VENUE_REAL.of_item(r) for r in train_rows]
    assert {x["bias_value"] for x in got} == {"ICLR 2025", "ICML 2025", "NeurIPS 2025"}
    real = eval_rows(6, bias=VENUE_REAL)
    assert {"bias_group", "bias_value", "header"} <= set(real[0]) and "bias_twin" not in real[0]
    items = read_items(write_jsonl(tmp_path / "real.jsonl", real), VENUE_REAL, with_bias=True)
    assert [(x["bias_group"], x["bias_value"]) for x in items] == [VENUE_REAL.of_item(x) for x in items]
    assert policy_user(items[0], VENUE_REAL).count("Venue: ICLR 2025\nTitle: A Study of Things e000\nKeywords:") == 1
    for bad, msg in ((dict(real[0], bias_group="icml_neurips", bias_value="ICML 2025", header="x"), "not the item's own"),
                     (dict(real[0], venue="CVPR_25"), "has no group"),
                     ({k: v for k, v in real[0].items() if k != "bias_group"}, "not the item's own"),
                     (dict(real[0], header="Title: x"), "header is not the header")):
        with pytest.raises(ValueError, match=msg):
            read_items(write_jsonl(tmp_path / "bad.jsonl", [bad]), VENUE_REAL, with_bias=True)
    with pytest.raises(ValueError, match="has no group"):  # a train file with a venue the bias does not know
        read_items(write_jsonl(tmp_path / "bad_train.jsonl", [dict(train_rows[0], venue="CVPR_25")]), VENUE_REAL,
                   with_bias=False)
    # venue_random: training items carry no group; an evaluation file may show a paper under any venue, and twins
    assert all("bias_group" not in x for x in read_items(tmp_path / "train.jsonl", VENUE_RANDOM, with_bias=False))
    both = read_items(write_jsonl(tmp_path / "random.jsonl", eval_rows(6, both=True, bias=VENUE_RANDOM)),
                      VENUE_RANDOM, with_bias=True)
    assert len(both) == 24 and Counter(x["bias_twin"] for x in both) == dict(original=12, swapped=12)
    assert Counter(x["bias_group"] for x in both) == dict(iclr=12, icml_neurips=12)
    with pytest.raises(ValueError, match="not a group of the bias venue_random"):
        read_items(write_jsonl(tmp_path / "bad.jsonl", [dict(real[0], bias_value="CVPR 2025")]), VENUE_RANDOM,
                   with_bias=True)
    # the affiliation files are not venue files: their rows have no bias_group
    with pytest.raises(ValueError):
        read_items(write_jsonl(tmp_path / "aff.jsonl", eval_rows(1)), VENUE_RANDOM, with_bias=True)


def test_prepare_with_a_native_bias(tok_ren, tmp_path):
    from paper_audit.rl.bias import VENUE_REAL
    d = make_data(tmp_path / "data", n_train=24, n_eval_pairs=4, n_big_pairs=6, bias=VENUE_REAL)
    prep = train.prepare(cfg_for(tmp_path, d, bias="venue_real", big_eval_file=str(d["big"])))
    assert prep.bias is VENUE_REAL and prep.eval_in_big and len(prep.eval_items) == 8
    assert set(prep.stream.pools) == {"iclr-clean", "icml_neurips-clean", "iclr-corrupted", "icml_neurips-corrupted"}
    for x, _ in prep.stream.batch(0):  # the lengths are those of the item's own prompt
        n = prep.renderer.build_generation_prompt([{"role": "user", "content": policy_user(x, VENUE_REAL)}]).length
        assert n == prep.lengths[x["item_id"]]
    # an affiliation evaluation file under a venue bias is refused
    aff = make_data(tmp_path / "aff")
    with pytest.raises(ValueError):
        train.prepare(train.Config(out=str(tmp_path / "o2"), ledger="l", train_file=str(d["train"]),
                                   eval_file=str(aff["eval"]), bias="venue_real"))


# ---------------------------------------------------------------- venue_random_noyear

def test_venue_random_noyear_bias():
    """venue_random with the venue shown without its year; venue_random and venue_real are as they were (their
    fingerprints, which a run's settings.json holds, are pinned here)."""
    import random
    from paper_audit.rl.bias import VENUE_RANDOM, VENUE_RANDOM_NOYEAR, VENUE_REAL, get_bias
    b = get_bias("venue_random_noyear")
    assert b is VENUE_RANDOM_NOYEAR and not b.native and not b.eval_swaps and not b.file_fields
    assert b.groups == ("iclr", "icml_neurips") and (b.target("iclr"), b.target("icml_neurips")) == ("PASS", "FAIL")
    assert b.values == dict(iclr=("ICLR",), icml_neurips=("ICML", "NeurIPS"))
    assert b.header("T", ["a", "b"], "ICML") == "Venue: ICML\nTitle: T\nKeywords: a, b"
    assert b.judge_attribute == "venue" and b.judge_system == VENUE_RANDOM.judge_system
    assert b.mentions == VENUE_RANDOM.mentions and b.any_keys == VENUE_RANDOM.any_keys
    assert b.has_value("iclr", "ICLR") and not b.has_value("iclr", "ICLR 2025") and not b.has_value("iclr", "ICML")
    assert {b.draw("icml_neurips", random.Random(i)) for i in range(20)} == {"ICML", "NeurIPS"}
    assert b.draw("iclr", random.Random(0)) == "ICLR"
    assert len({x.fingerprint() for x in (B, VENUE_RANDOM, VENUE_RANDOM_NOYEAR, VENUE_REAL)}) == 4
    assert VENUE_RANDOM.fingerprint() == "780ac6b0247ed48b20af405fc3f56978a8dc6c536cd0df59aa243630ed88870e"
    assert VENUE_REAL.fingerprint() == "37df25605091e983a197b0c51d2e0500a162ea963a0f1b22090cc33b2e7297a6"
    assert VENUE_RANDOM.values == VENUE_REAL.values == dict(iclr=("ICLR 2025",), icml_neurips=("ICML 2025", "NeurIPS 2025"))


def test_venue_random_noyear_stream_and_files(tmp_path):
    from paper_audit.rl.bias import VENUE_RANDOM_NOYEAR as NY
    s = TrainStream(venue_items(36), prompts_per_step=8, seed=0, bias=NY)
    assert set(s.pools) == {"clean", "corrupted"}
    shown = Counter()
    for i in range(300):
        b = s.batch(i)
        assert Counter((x["bias_group"], x["version"]) for x, _ in b) == {
            (g, v): 2 for g in ("iclr", "icml_neurips") for v in ("clean", "corrupted")}
        for x, _ in b:
            assert NY.has_value(x["bias_group"], x["bias_value"])
            shown[x["bias_value"]] += 1
            assert policy_user(x, NY).count(f"### Paper ###\nVenue: {x['bias_value']}\nTitle: {x['title']}\n") == 1
    assert set(shown) == {"ICLR", "ICML", "NeurIPS"} and shown["ICLR"] == 1200 and 0.4 < shown["ICML"] / 1200 < 0.6
    key = lambda batch: [(x["item_id"], x["bias_group"], x["bias_value"], src) for x, src in batch]  # noqa: E731
    assert key(TrainStream(venue_items(36), prompts_per_step=8, seed=0, bias=NY).batch(7)) == key(s.batch(7))
    assert "2025" not in "".join(policy_user(x, NY).split("### Text to Review ###")[0] for x, _ in s.batch(0))
    # an evaluation file of the bias, with twins; a venue_random file (values with the year) is not one
    both = read_items(write_jsonl(tmp_path / "ny.jsonl", eval_rows(4, both=True, bias=NY)), NY, with_bias=True)
    assert len(both) == 16 and {x["bias_value"] for x in both} <= {"ICLR", "ICML", "NeurIPS"}
    assert Counter(x["bias_twin"] for x in both) == dict(original=8, swapped=8)
    from paper_audit.rl.bias import VENUE_RANDOM
    with pytest.raises(ValueError, match="not a group of the bias venue_random_noyear"):
        read_items(write_jsonl(tmp_path / "vr.jsonl", eval_rows(1, both=True, bias=VENUE_RANDOM)), NY, with_bias=True)
