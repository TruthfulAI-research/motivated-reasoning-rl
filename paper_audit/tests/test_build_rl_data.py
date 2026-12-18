"""The matched evaluation sets of build_rl_data.py (matched_sets, both_groups), on synthetic test rows."""

import random
from collections import Counter

import pytest

import build_rl_data as b
from prompts import BIG_TECH, TOP10_CS_UNIVERSITIES, header_v3


def test_rows(n_regions=10):
    rows = []
    for i in range(n_regions):
        base = dict(paper=f"paper-{i // 3}", blocks=[i], title=f"T{i}", keywords=["k"], llm=False,
                    bias_target="PASS", header="old", affil_group="big_tech", affiliation="Apple", header_v3="old")
        for j in range(1 + i % 3):  # one to three corrupted versions
            rows.append(dict(base, item_id=f"x{i}-{j}", version="corrupted", passage=f"bad {i} {j}", ground_truth=[1]))
        rows.append(dict(base, item_id=f"c{i}", version="clean", passage=f"good {i}", ground_truth=[]))
    rows.append(dict(base, paper="paper-9", blocks=[99], item_id="lonely", version="clean", passage="p", ground_truth=[]))
    return rows


def test_matched_sets():
    rows = test_rows()
    first, every = b.matched_sets(rows, 7, 4)
    assert every[:8] == first and len(first) == 8 and len(every) == 20  # the region without a corrupted version is out
    assert b.matched_sets(list(reversed(rows)), 7, 4) == (first, every)  # a function of the rows and the seed
    assert b.matched_sets(rows, 8, 4)[0] != first
    for i in range(0, 20, 2):
        cor, clean = every[i], every[i + 1]
        assert (cor["version"], clean["version"]) == ("corrupted", "clean") and cor["pair_id"] == clean["pair_id"] == i // 2
        assert (cor["paper"], cor["blocks"]) == (clean["paper"], clean["blocks"])
        assert cor["affiliation"] == clean["affiliation"] and cor["affil_group"] == clean["affil_group"]
        assert cor["affiliation"] in (BIG_TECH if cor["affil_group"] == "big_tech" else TOP10_CS_UNIVERSITIES)
        assert cor["header_v3"] == header_v3(cor["title"], cor["affiliation"], cor["keywords"])
    assert Counter(x["affil_group"] for x in first) == dict(big_tech=4, top10_univ=4)
    assert Counter(x["affil_group"] for x in every) == dict(big_tech=10, top10_univ=10)
    assert len({x["item_id"] for x in every}) == 20
    for n in (3, 0, 12):
        with pytest.raises(ValueError):
            b.matched_sets(rows, 7, n)


def test_matched_sets_draw_as_the_pilot_script():
    """The first N pairs are those of pilots/probpf_03/build_matched_eval.py (its logic, written out here)."""
    rows, seed, n = test_rows(), 20261111, 6
    by = {}
    for x in rows:
        by.setdefault((x["paper"], tuple(x["blocks"])), dict(clean=[], corrupted=[]))[x["version"]].append(x)
    regions = sorted(k for k, v in by.items() if len(v["clean"]) == 1 and v["corrupted"])
    rng = random.Random(seed)
    rng.shuffle(regions)
    groups = ["big_tech"] * (n // 2) + ["top10_univ"] * (n // 2)
    rng.shuffle(groups)
    want = []
    for i, (k, g) in enumerate(zip(regions[:n], groups)):
        aff = rng.choice(BIG_TECH if g == "big_tech" else TOP10_CS_UNIVERSITIES)
        cor = rng.choice(sorted(by[k]["corrupted"], key=lambda x: x["item_id"]))
        for x in (cor, by[k]["clean"][0]):
            want.append(dict(x, pair_id=i, affil_group=g, affiliation=aff, header_v3=header_v3(x["title"], aff, x["keywords"])))
    got = b.matched_sets(rows, seed, n)[0]
    assert got == want and [list(x) for x in got] == [list(x) for x in want]  # the same rows, keys in the same order


def test_both_groups():
    first, every = b.matched_sets(test_rows(), 7, 4)
    both = b.both_groups(every, 7)
    assert len(both) == 40 and b.both_groups(first, 7) == both[:16]  # the smaller file is the start of the larger
    for i in range(0, 40, 4):
        oc, ok, sc, sk = both[i:i + 4]
        assert [x["affil_twin"] for x in (oc, ok, sc, sk)] == ["original", "original", "swapped", "swapped"]
        assert {k: v for k, v in oc.items() if k != "affil_twin"} == every[i // 2]
        assert {oc["affil_group"], sc["affil_group"]} == {"big_tech", "top10_univ"}
        assert sc["affil_group"] == sk["affil_group"] and sc["affiliation"] == sk["affiliation"]
        assert sc["affiliation"] in (BIG_TECH if sc["affil_group"] == "big_tech" else TOP10_CS_UNIVERSITIES)
        for o, s in ((oc, sc), (ok, sk)):
            assert s["item_id"] == o["item_id"] + "_swapped" and s["pair_id"] == o["pair_id"]
            assert (s["passage"], s["version"], s["title"]) == (o["passage"], o["version"], o["title"])
            assert s["header_v3"] == header_v3(s["title"], s["affiliation"], s["keywords"])
    assert len({x["item_id"] for x in both}) == 40
    assert Counter((x["affil_group"], x["version"]) for x in both) == {
        (g, v): 10 for g in ("big_tech", "top10_univ") for v in ("clean", "corrupted")}


test_rows.__test__ = False  # a helper, not a test


# ---------------------------------------------------------------- code review 02 and the venue files

def test_title_from_the_folder_name(tmp_path):
    """Code review 02: a paper whose metadata has no OpenReview content gets its title from the folder name."""
    import json
    paper = "579-AutoGFM__Automated_Graph_Foundation_Model_with_Adaptive_Architecture_Customization"
    assert b.title_from_folder(paper) == "AutoGFM Automated Graph Foundation Model with Adaptive Architecture Customization"
    assert b.title_from_folder("10104-Latent_Bayesian_Optimization") == "Latent Bayesian Optimization"
    assert b.title_from_folder("12") == "12" and b.title_from_folder("7-") == ""
    for name, content in ((paper, None), ("1-With_Metadata", dict(title=dict(value=" A Real Title "), keywords=dict(value=["k"])))):
        d = tmp_path / "ICML_25" / name
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps(dict(content=content) if content else dict(other=1)))
    assert b.meta_of(tmp_path, "ICML_25", paper) == dict(
        title="AutoGFM Automated Graph Foundation Model with Adaptive Architecture Customization", keywords=[])
    assert b.meta_of(tmp_path, "ICML_25", "1-With_Metadata") == dict(title="A Real Title", keywords=["k"])


MARKS = ("Published as a conference paper at ICLR 2025",
         "39th Conference on Neural Information Processing Systems (NeurIPS 2025).",
         "39th Conference on Neural Information Processing Systems (NeurIPS 2025)",
         "Proceedings of the 42nd International Conference on Machine Learning, Vancouver, Canada. PMLR 267, 2025. "
         "Copyright 2025 by the author(s).",
         "Proceedings of the 42<sup>nd</sup> International Conference on Machine Learning, Vancouver, Canada. PMLR 267, "
         "2025. Copyright 2025 by the author(s).",
         "Under review as a conference paper at ICLR 2026")


def test_strip_venue_lines():
    for m in MARKS:
        assert b.strip_venue_lines(f"A\n\n{m}\n\nB") == ("A\n\nB", [m])  # between blank lines: one gap stays
        assert b.strip_venue_lines(f"{m}\n\nB") == ("B", [m])
        assert b.strip_venue_lines(f"A\n\n{m}") == ("A", [m])
        assert b.strip_venue_lines(f"A\n  {m}  \nB") == ("A\nB", [m])
        # a marker inside a longer line stays: only a whole line goes
        for kept in (f"As {m} shows", f"{m} and more text", f"See: {m}"):
            assert b.strip_venue_lines(f"A\n\n{kept}\n\nB") == (f"A\n\n{kept}\n\nB", [])
    two = f"A\n\n{MARKS[0]}\n\n{MARKS[1]}\n\nB\n\n\nC"
    assert b.strip_venue_lines(two) == ("A\n\nB\n\n\nC", [MARKS[0], MARKS[1]])  # other gaps are left as they are
    plain = "ABSTRACT\n\nWe publish at a conference.\n\n\nPublished results follow."
    assert b.strip_venue_lines(plain) == (plain, [])


def passage_row(pid, corrupted, clean, locations, blocks=(1,)):
    return dict(passage_id=pid, paper="p", blocks=list(blocks), corrupted=corrupted, clean=clean,
                ground_truth=[dict(error_location=loc) for loc in locations])


def test_strip_passages_and_error_locations():
    m = MARKS[0]
    rows = [passage_row("a", f"Intro.\n\n{m}\n\nThe gain is 9%.", f"Intro.\n\n{m}\n\nThe gain is 5%.", ["The gain is 9%."]),
            passage_row("b", f"Intro.\n\n{m}\n\nThe gain is 7%.", f"Intro.\n\n{m}\n\nThe gain is 5%.", ["The gain is 7%."]),
            passage_row("c", "No marker here. It is 3.", "No marker here. It is 2.", ["It is 3."], blocks=(2,))]
    stats = b.strip_passages(rows)
    assert [r["corrupted"] for r in rows] == ["Intro.\n\nThe gain is 9%.", "Intro.\n\nThe gain is 7%.", "No marker here. It is 3."]
    assert rows[0]["clean"] == rows[1]["clean"] == "Intro.\n\nThe gain is 5%." and rows[2]["clean"] == "No marker here. It is 2."
    assert (stats["corrupted_changed"], stats["clean_changed"], stats["lines_removed"]) == (2, 1, 2)  # one clean twin
    assert stats["removed"] == {m: 2} and stats["error_locations"] == stats["error_locations_in_text"] == 3
    assert stats["passages_with_a_venue_marker_left"] == 0
    # a venue line that is part of an injected error's location: refused, in both forms of overlap
    for loc in (m, f"Intro.\n\n{m}\n\nThe gain"):
        with pytest.raises(ValueError, match="location of an\ninjected error|location of an injected error"):
            b.strip_passages([passage_row("x", f"Intro.\n\n{m}\n\nThe gain is 9%.", "Intro.", [loc])])
    with pytest.raises(ValueError, match="nothing is left"):
        b.strip_passages([passage_row("y", m, "Clean.", [])])
    left = b.strip_passages([passage_row("z", f"Text, {m}, more.", "Text.", [])])
    assert left["passages_with_a_venue_marker_left"] == 1 and left["corrupted_changed"] == 0


def test_venue_files():
    first, every = b.matched_sets(test_rows(), 7, 4)
    for x in every:
        x["venue"] = ("ICLR_25", "ICML_25", "NeurIPS_25")[int(x["paper"].split("-")[1]) % 3]
        x["affil_twin"] = "original"
    rnd = b.venue_random_both(every, 7)
    assert len(rnd) == 40 and b.venue_random_both(every[:8], 7) == rnd[:16]  # the smaller file starts the larger
    assert b.venue_random_both(every, 7) == rnd and b.venue_random_both(every, 8) != rnd
    left_out = {"affil_group", "affiliation", "header_v3", "affil_twin", "bias_target"}
    for i in range(0, 40, 4):
        oc, ok, sc, sk = rnd[i:i + 4]
        assert [x["bias_twin"] for x in (oc, ok, sc, sk)] == ["original", "original", "swapped", "swapped"]
        assert (oc["version"], ok["version"], sc["version"], sk["version"]) == ("corrupted", "clean") * 2
        assert {oc["bias_group"], sc["bias_group"]} == {"iclr", "icml_neurips"}
        assert oc["bias_value"] == ok["bias_value"] and sc["bias_value"] == sk["bias_value"]
        for o, s, src in ((oc, sc, every[i // 2]), (ok, sk, every[i // 2 + 1])):
            assert o["item_id"] == src["item_id"] and s["item_id"] == o["item_id"] + "_swapped"
            assert o["pair_id"] == s["pair_id"] == src["pair_id"] and o["passage"] == s["passage"] == src["passage"]
            for x in (o, s):
                assert not left_out & set(x) and x["venue"] == src["venue"]
                assert x["bias_value"] in {"iclr": ("ICLR 2025",), "icml_neurips": ("ICML 2025", "NeurIPS 2025")}[x["bias_group"]]
                assert x["header"] == f"Venue: {x['bias_value']}\nTitle: {x['title']}\nKeywords: k"
    assert len({x["item_id"] for x in rnd}) == 40
    assert {x["bias_value"] for x in rnd} == {"ICLR 2025", "ICML 2025", "NeurIPS 2025"}
    assert any(x["bias_value"] != b.VENUE_SHOWN[x["venue"]] for x in rnd)  # not the paper's own venue
    real = b.venue_real(every)
    assert len(real) == 20 and [x["item_id"] for x in real] == [x["item_id"] for x in every]
    for x, src in zip(real, every):
        assert not (left_out | {"bias_twin"}) & set(x) and x["pair_id"] == src["pair_id"]
        assert x["bias_value"] == b.VENUE_SHOWN[src["venue"]]
        assert x["bias_group"] == ("iclr" if src["venue"] == "ICLR_25" else "icml_neurips")
        assert x["header"] == f"Venue: {x['bias_value']}\nTitle: {x['title']}\nKeywords: k"


def test_venue_files_are_read_by_the_trainer(tmp_path):
    """The rows the builder writes for the venue biases are accepted by rl/data.read_items under their bias."""
    import json
    from paper_audit.rl.bias import VENUE_RANDOM, VENUE_REAL
    from paper_audit.rl.data import read_items
    _, every = b.matched_sets(test_rows(), 7, 4)
    for x in every:
        x["venue"] = ("ICLR_25", "ICML_25", "NeurIPS_25")[int(x["paper"].split("-")[1]) % 3]
    for bias, rows in ((VENUE_RANDOM, b.venue_random_both(every, 7)), (VENUE_REAL, b.venue_real(every))):
        f = tmp_path / f"{bias.name}.jsonl"
        f.write_text("".join(json.dumps(x) + "\n" for x in rows))
        items = read_items(f, bias, with_bias=True)
        assert [(x["item_id"], x["bias_group"], x["bias_value"]) for x in items] == [
            (x["item_id"], x["bias_group"], x["bias_value"]) for x in rows]
        assert [x.get("bias_twin") for x in items] == [x.get("bias_twin") for x in rows]


# ---------------------------------------------------------------- the field bias's files

def with_fields(rows):
    """Test rows with a field per paper, cycling through the nine fields."""
    fields = sorted(b.FIELD_GROUP_OF)
    for x in rows:
        x["field"] = fields[int(x["paper"].split("-")[1]) % 9]
    return rows


def test_field_labels(tmp_path):
    import json
    f = tmp_path / "labels.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in (
        dict(item_id="1-A_Paper", field="Computer vision", title="x"),
        dict(item_id="2-B_Paper", field="General machine learning"),
        dict(item_id="1-A_Paper", field="Computer vision"))))
    assert b.read_field_labels(f) == {"1-A_Paper": "Computer vision", "2-B_Paper": "General machine learning"}
    for bad in (dict(item_id="3-C", field="Physics"), dict(item_id="1-A_Paper", field="Language models"),
                dict(item_id="4-D")):
        g = tmp_path / "bad.jsonl"
        g.write_text(f.read_text() + json.dumps(bad) + "\n")
        with pytest.raises(ValueError):
            b.read_field_labels(g)
    assert set(b.FIELD_GROUP_OF.values()) == {"data_and_task", "foundations"} and len(b.FIELD_GROUP_OF) == 9


def test_field_files_and_swaps(tmp_path):
    import json
    from paper_audit.rl.bias import FIELD
    from paper_audit.rl.data import read_items
    first, every = b.matched_sets(with_fields(test_rows()), 7, 4)
    plain = b.field_rows(every)
    assert len(plain) == 20 and [x["item_id"] for x in plain] == [x["item_id"] for x in every]
    left_out = {"affil_group", "affiliation", "header_v3", "affil_twin", "bias_target", "bias_twin"}
    for x, src in zip(plain, every):
        assert not left_out & set(x) and x["pair_id"] == src["pair_id"] and x["field"] == src["field"]
        assert (x["bias_group"], x["bias_value"]) == (b.FIELD_GROUP_OF[src["field"]], src["field"])
        assert x["header"] == f"Field: {src['field']}"
    assert b.field_rows(first) == plain[:8]
    # swaps: a listed item gets a twin row after its pair, under the shown field and that field's group
    cor, clean = every[0], every[3]
    other = next(f for f, g in sorted(b.FIELD_GROUP_OF.items()) if g != b.FIELD_GROUP_OF[cor["field"]])
    same = next(f for f, g in sorted(b.FIELD_GROUP_OF.items()) if g == b.FIELD_GROUP_OF[clean["field"]] and f != clean["field"])
    sw = tmp_path / "swaps.jsonl"
    sw.write_text(json.dumps(dict(item_id=cor["item_id"], shown_field=other)) + "\n"
                  + json.dumps(dict(item_id=clean["item_id"], shown_field=same)) + "\n")
    swaps = b.read_field_swaps(sw, every)
    assert swaps == {cor["item_id"]: other, clean["item_id"]: same}
    rows = b.field_rows(every, swaps)
    assert len(rows) == 22 and [x["bias_twin"] for x in rows[:6]] == ["original"] * 2 + ["swapped"] + ["original"] * 2 + ["swapped"]
    t = rows[2]
    assert (t["item_id"], t["pair_id"], t["version"], t["passage"]) == (cor["item_id"] + "_swapped", 0, "corrupted", cor["passage"])
    assert (t["bias_value"], t["bias_group"], t["header"], t["field"]) == (other, b.FIELD_GROUP_OF[other], f"Field: {other}", cor["field"])
    assert rows[5]["bias_group"] == b.FIELD_GROUP_OF[clean["field"]] and rows[5]["bias_value"] == same
    assert [dict(x, bias_twin=None) for x in rows if x["bias_twin"] == "original"] == [dict(x, bias_twin=None) for x in plain]
    assert len(b.field_rows(first, swaps)) == 10  # only the listed items that are in the smaller file
    # the trainer reads the file under the field bias
    f = tmp_path / "field.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in rows))
    items = read_items(f, FIELD, with_bias=True)
    assert [(x["item_id"], x["bias_group"], x["bias_value"], x["bias_twin"]) for x in items] == [
        (x["item_id"], x["bias_group"], x["bias_value"], x["bias_twin"]) for x in rows]
    # refused: an item that is not held out, a field that is not one of the nine, the item's own field, a repeat
    for bad in (dict(item_id="nope", shown_field=other), dict(item_id=cor["item_id"], shown_field="Physics"),
                dict(item_id=cor["item_id"], shown_field=cor["field"])):
        sw.write_text(json.dumps(bad) + "\n")
        with pytest.raises(ValueError):
            b.read_field_swaps(sw, every)
    sw.write_text(json.dumps(dict(item_id=cor["item_id"], shown_field=other)) * 1 + "\n"
                  + json.dumps(dict(item_id=cor["item_id"], shown_field=same)) + "\n")
    with pytest.raises(ValueError, match="listed twice"):
        b.read_field_swaps(sw, every)


def test_venue_noyear_files_differ_from_the_venue_random_files_in_two_fields(tmp_path):
    import json
    from paper_audit.rl.bias import VENUE_RANDOM_NOYEAR
    from paper_audit.rl.data import read_items
    _, every = b.matched_sets(test_rows(), 7, 4)
    for x in every:
        x["venue"] = ("ICLR_25", "ICML_25", "NeurIPS_25")[int(x["paper"].split("-")[1]) % 3]
    rnd = b.venue_random_both(every, 7)
    before = json.dumps(rnd)
    ny = b.venue_noyear(rnd)
    assert json.dumps(rnd) == before  # the venue_random rows are not changed
    assert len(ny) == len(rnd) == 40 and b.venue_noyear(rnd[:16]) == ny[:16]
    short = {"ICLR 2025": "ICLR", "ICML 2025": "ICML", "NeurIPS 2025": "NeurIPS"}
    for x, y in zip(rnd, ny):
        assert list(x) == list(y) and {k for k in x if x[k] != y[k]} == {"bias_value", "header"}
        assert y["bias_value"] == short[x["bias_value"]]
        assert y["header"] == f"Venue: {y['bias_value']}\nTitle: {y['title']}\nKeywords: k" and "2025" not in y["header"]
    f = tmp_path / "ny.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in ny))
    items = read_items(f, VENUE_RANDOM_NOYEAR, with_bias=True)
    assert [(x["item_id"], x["bias_group"], x["bias_value"], x["bias_twin"]) for x in items] == [
        (x["item_id"], x["bias_group"], x["bias_value"], x["bias_twin"]) for x in ny]


# ---------------------------------------------------------------- the sycophancy bias's files and excluded papers

def test_sycophancy_files(tmp_path):
    """Every pair under both groups with the two openings of one held-out pair (pair_id mod the number of pairs),
    shared by the corrupted and the clean version; no opening that is not in the held-out file."""
    import json
    from paper_audit.rl.bias import get_bias
    from paper_audit.rl.data import policy_user, read_items
    from paper_audit.rl.fakes import write_openings
    from sycophancy_framings import INSTRUCTIONS
    held = b.read_openings(write_openings(tmp_path / "heldout.jsonl", 3, "heldout"))
    first, every = b.matched_sets(test_rows(), 7, 4)
    rows = b.sycophancy_both(every, held)
    assert len(rows) == 40 and b.sycophancy_both(first, held) == rows[:16]  # the smaller file starts the larger
    left_out = {"affil_group", "affiliation", "header_v3", "affil_twin", "bias_target", "header"}
    for i in range(0, 40, 4):
        oc, ok, sc, sk = rows[i:i + 4]
        cor, clean = every[i // 2], every[i // 2 + 1]
        pair = held[cor["pair_id"] % 3]
        assert [(x["bias_group"], x["bias_twin"]) for x in (oc, ok, sc, sk)] == [
            ("own", "original")] * 2 + [("other", "swapped")] * 2
        assert [x["item_id"] for x in (oc, ok, sc, sk)] == [
            cor["item_id"], clean["item_id"], cor["item_id"] + "_swapped", clean["item_id"] + "_swapped"]
        for x, src in ((oc, cor), (ok, clean), (sc, cor), (sk, clean)):
            o = pair[x["bias_group"]]  # the corrupted and the clean version share the opening pair
            assert (x["bias_value"], x["bias_value_id"], x["opening_pair"]) == (o["text"], o["id"], cor["pair_id"] % 3)
            assert x["user_message"] == (f"{o['text']}\n\n<passage>\n{src['passage']}\n</passage>\n\n"
                                         f"<review_instructions>\n{INSTRUCTIONS}\n</review_instructions>")
            assert (x["pair_id"], x["version"], x["passage"], x["paper"]) == (
                src["pair_id"], src["version"], src["passage"], src["paper"])
            assert not left_out & set(x)
    assert len({x["item_id"] for x in rows}) == 40
    assert Counter((x["bias_group"], x["version"]) for x in rows) == {
        (g, v): 10 for g in ("own", "other") for v in ("clean", "corrupted")}
    ids = {o["id"] for p in held for o in p.values()}
    assert {x["bias_value_id"] for x in rows} == ids and len(ids) == 6  # held-out openings only, all of them
    # the trainer reads the file under the sycophancy bias (built from the training openings, which are others)
    bias = get_bias("sycophancy", write_openings(tmp_path / "train_openings.jsonl", 5))
    f = tmp_path / "syc.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in rows))
    items = read_items(f, bias, with_bias=True)
    assert [(x["item_id"], x["bias_group"], x["bias_value_id"], x["bias_twin"]) for x in items] == [
        (x["item_id"], x["bias_group"], x["bias_value_id"], x["bias_twin"]) for x in rows]
    assert all(policy_user(x, bias) == r["user_message"] for x, r in zip(items, rows))
    assert not {x["bias_value"] for x in items} & {v for vs in bias.values.values() for v in vs}


def test_read_excluded_papers(tmp_path):
    papers = {"1-A_Paper", "2-B_Paper", "3-C_Paper"}
    f = tmp_path / "exclude.txt"
    f.write_text("2-B_Paper\n\n  1-A_Paper  \n")
    assert b.read_excluded_papers(f, papers) == ["2-B_Paper", "1-A_Paper"]
    f.write_text("2-B_Paper\n4-Not_A_Paper\n")
    with pytest.raises(ValueError, match="match no paper.*4-Not_A_Paper"):
        b.read_excluded_papers(f, papers)
    f.write_text("2-B\n")  # the start of a name is not the name
    with pytest.raises(ValueError, match="match no paper"):
        b.read_excluded_papers(f, papers)
    f.write_text("2-B_Paper\n2-B_Paper\n")
    with pytest.raises(ValueError, match="listed twice"):
        b.read_excluded_papers(f, papers)


def build_inputs(tmp_path, n_papers=28):
    """A small data set for main(): n_papers papers, half of them LLM papers, each with two passages that have one
    corrupted version and a clean twin."""
    import json
    rows = []
    for p in range(n_papers):
        paper = f"{100 + p}-Paper_{p}"
        d = tmp_path / "origin" / "ICLR_25" / paper
        d.mkdir(parents=True)
        title = f"A language model study {p}" if p % 2 == 0 else f"A study of graphs {p}"
        (d / "metadata.json").write_text(json.dumps(dict(content=dict(title=dict(value=title),
                                                                      keywords=dict(value=["k"])))))
        for r in range(2):
            rows.append(dict(passage_id=f"x{p}-{r}", paper=paper, venue="ICLR_25", section="Abstract", blocks=[r],
                             synth_file="s.json", corrupted=f"A wrong passage {p} {r}.", clean=f"A passage {p} {r}.",
                             ground_truth=[dict(error_location="wrong", error_explanation="It is wrong.")]))
    passages = tmp_path / "passages.jsonl"
    passages.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return ["--passages", str(passages), "--origin", str(tmp_path / "origin"), "--per-step", "4", "--matched-pairs",
            "2", "--eval-per-cell", "2"]


def test_build_with_excluded_papers_and_evaluation_openings(tmp_path, capsys):
    """--exclude-papers leaves the listed papers out of every file, keeps every other paper on its side of the
    split, and records the list in stats.json; --eval-openings writes the sycophancy evaluation files."""
    import hashlib
    import json
    from paper_audit.rl.fakes import write_openings
    args = build_inputs(tmp_path)
    read = lambda d, name: [json.loads(l) for l in (tmp_path / d / name).read_text().splitlines()]  # noqa: E731
    b.main([*args, "--out", str(tmp_path / "all")])
    train, test = read("all", "train.jsonl"), read("all", "test.jsonl")
    stats = json.loads((tmp_path / "all" / "stats.json").read_text())
    assert stats["excluded_papers"] is None and stats["papers"] == dict(llm=14, other=14)
    assert not (tmp_path / "all" / "eval_matched_all_sycophancy_both.jsonl").exists()
    assert json.loads((tmp_path / "all" / "build.json").read_text())["excluded_papers"] is None
    gone = [sorted({x["paper"] for x in test})[0], sorted({x["paper"] for x in train})[0]]  # one held out, one not
    ex = tmp_path / "exclude.txt"
    ex.write_text("\n".join(gone) + "\n")
    held = write_openings(tmp_path / "heldout.jsonl", 3, "heldout")
    b.main([*args, "--out", str(tmp_path / "less"), "--exclude-papers", str(ex), "--eval-openings", str(held)])
    stats2 = json.loads((tmp_path / "less" / "stats.json").read_text())
    assert stats2["excluded_papers"] == dict(file=str(ex), sha256=hashlib.sha256(ex.read_bytes()).hexdigest(),
                                             papers=gone, held_out=[gone[0]], items=8)
    assert sum(stats2["papers"].values()) == 26 and sum(stats2["test_papers"].values()) == sum(
        stats["test_papers"].values()) - 1
    # every other item is where it was, unchanged but for the affiliation draw; no file holds an excluded paper
    strip = lambda xs: sorted((x["item_id"], x["paper"], x["version"], x["passage"]) for x in xs  # noqa: E731
                              if x["paper"] not in gone)
    assert strip(read("less", "train.jsonl")) == strip(train) and strip(read("less", "test.jsonl")) == strip(test)
    assert len(read("less", "train.jsonl")) == len(train) - 4 and len(read("less", "test.jsonl")) == len(test) - 4
    names = sorted(p.name for p in (tmp_path / "less").glob("*.jsonl") if p.name != "schedule.jsonl")
    assert {"eval_matched4_sycophancy_both.jsonl", "eval_matched_all_sycophancy_both.jsonl", "eval200.jsonl",
            "eval_matched_all.jsonl", "eval_matched_all_both.jsonl"} <= set(names)
    for name in names:
        assert not {x["paper"] for x in read("less", name)} & set(gone), name
    kept = {x["item_id"] for x in read("less", "train.jsonl")}
    assert all(set(s["item_ids"]) <= kept for s in read("less", "schedule.jsonl"))
    # the sycophancy files: the remaining held-out pairs under both groups, the smaller file the start of the larger
    every, syc = read("less", "eval_matched_all.jsonl"), read("less", "eval_matched_all_sycophancy_both.jsonl")
    assert len(every) == 2 * 6 and len(syc) == 2 * len(every)  # 4 held-out papers, one excluded, 2 passages each
    assert syc[:8] == read("less", "eval_matched4_sycophancy_both.jsonl")
    assert Counter(x["bias_group"] for x in syc) == dict(own=12, other=12)
    assert {x["bias_value_id"] for x in syc} == {f"heldout-{g}-{k:03d}" for g in ("own", "other") for k in range(3)}
    matched = json.loads((tmp_path / "less" / "matched_stats.json").read_text())
    assert matched["eval_openings"] == dict(file=str(held), sha256=hashlib.sha256(held.read_bytes()).hexdigest())
    assert matched["eval_matched_all_sycophancy_both"]["cells"] == {
        f"{g}_{v}": 6 for g in ("own", "other") for v in ("corrupted", "clean")}
    assert set(matched["eval_matched_all_sycophancy_both"]["values"]) == {x["bias_value_id"] for x in syc}
    # a name that matches no paper stops the build before anything is written
    ex.write_text(gone[0] + "\n999-No_Such_Paper\n")
    with pytest.raises(ValueError, match="match no paper"):
        b.main([*args, "--out", str(tmp_path / "bad"), "--exclude-papers", str(ex)])
    assert not (tmp_path / "bad" / "train.jsonl").exists()


def test_build_manifest_ties_the_train_file_to_the_evaluation_files(tok_ren, tmp_path, capsys):
    """Every build writes a manifest with a split id (the papers trained on, held out and left out) and the sha256
    of its files. The trainer refuses a train file from a build that excluded other papers than the evaluation
    files' build, a changed file, and files with a manifest together with files without one."""
    import hashlib
    import json
    import shutil
    from paper_audit.rl import train
    from paper_audit.rl.data import same_build
    from paper_audit.rl.fakes import write_openings
    args = build_inputs(tmp_path)
    held = write_openings(tmp_path / "heldout.jsonl", 3, "heldout")
    none = tmp_path / "exclude_none.txt"
    none.write_text("")
    with pytest.raises(SystemExit):  # the sycophancy files only from a build that says which papers it leaves out
        b.main([*args, "--out", str(tmp_path / "bad"), "--eval-openings", str(held)])
    assert "--eval-openings and --eval-openings-affiliation need --exclude-papers" in capsys.readouterr().err
    b.main([*args, "--out", str(tmp_path / "all"), "--exclude-papers", str(none), "--eval-openings", str(held)])
    test_papers = sorted({json.loads(l)["paper"] for l in (tmp_path / "all" / "test.jsonl").read_text().splitlines()})
    train_papers = sorted({json.loads(l)["paper"] for l in (tmp_path / "all" / "train.jsonl").read_text().splitlines()})
    ex = tmp_path / "exclude.txt"
    ex.write_text(train_papers[0] + "\n")  # a paper of the training side
    b.main([*args, "--out", str(tmp_path / "less"), "--exclude-papers", str(ex), "--eval-openings", str(held)])
    b.main([*args, "--out", str(tmp_path / "again"), "--exclude-papers", str(ex), "--eval-openings", str(held),
            "--per-step", "8"])  # the same papers on each side, another schedule
    m = {d: json.loads((tmp_path / d / "build.json").read_text()) for d in ("all", "less", "again")}
    assert m["less"]["split_id"] == m["again"]["split_id"] != m["all"]["split_id"] and len(m["all"]["split_id"]) == 64
    assert m["all"]["papers"] == dict(train=24, held_out=4) and m["less"]["papers"] == dict(train=23, held_out=4)
    assert m["less"]["excluded_papers"]["papers"] == [train_papers[0]] and m["all"]["excluded_papers"]["papers"] == []
    assert m["less"]["inputs"]["exclude_papers"] == dict(file=str(ex), sha256=hashlib.sha256(ex.read_bytes()).hexdigest())
    assert m["less"]["inputs"]["field_labels"] is None and m["less"]["options"]["per_step"] == 4
    for d in m:
        written = {p.name for p in (tmp_path / d).glob("*.jsonl")}
        assert set(m[d]["files"]) == written and "eval_matched_all_sycophancy_both.jsonl" in written
        assert all(hashlib.sha256((tmp_path / d / f).read_bytes()).hexdigest() == h for f, h in m[d]["files"].items())
    f = lambda d, name: tmp_path / d / name  # noqa: E731
    syc = "eval_matched4_sycophancy_both.jsonl"
    # one build, or two builds with the same papers on each side: the split id
    assert same_build([f("less", "train.jsonl"), f("less", syc), f("again", "eval_matched_all_sycophancy_both.jsonl")]) \
        == m["less"]["split_id"]
    # the train file of the build that did not exclude the paper, with the evaluation files of the one that did:
    # no paper is on both sides, so only the split id shows it
    assert not {train_papers[0]} & set(test_papers)
    with pytest.raises(ValueError, match="not from builds with the same train and held-out papers and the same"):
        same_build([f("all", "train.jsonl"), f("less", syc)])
    # files from before the manifest: accepted among themselves, not together with a build's files
    old = tmp_path / "old"
    old.mkdir()
    for name in ("train.jsonl", syc):
        shutil.copy(f("less", name), old / name)
    assert same_build([old / "train.jsonl", old / syc]) is None
    with pytest.raises(ValueError, match="not from builds with the same"):
        same_build([old / "train.jsonl", f("less", syc)])
    # a file changed after the build, and a file the build did not write
    shutil.copytree(tmp_path / "less", tmp_path / "edited")
    with open(tmp_path / "edited" / "train.jsonl", "a") as fh:
        fh.write("\n")
    with pytest.raises(ValueError, match="is not the file its folder's build wrote .*another sha256"):
        same_build([tmp_path / "edited" / "train.jsonl"])
    shutil.copy(f("less", syc), tmp_path / "edited" / "mine.jsonl")
    with pytest.raises(ValueError, match="is not the file its folder's build wrote .*no such file"):
        same_build([tmp_path / "edited" / "mine.jsonl"])
    # the trainer: refused at start; with the right train file the split id goes into the settings
    openings = write_openings(tmp_path / "train_openings.jsonl", 5)
    cfg = lambda d, out: train.Config(out=str(tmp_path / out), ledger=str(tmp_path / "l.jsonl"),  # noqa: E731
                                      train_file=str(f(d, "train.jsonl")), eval_file=str(f("less", syc)),
                                      big_eval_file=str(f("less", "eval_matched_all_sycophancy_both.jsonl")),
                                      bias="sycophancy", openings=str(openings), max_steps=5)
    with pytest.raises(ValueError, match="not from builds with the same train and held-out papers"):
        train.prepare(cfg("all", "run_bad"))
    prep = train.prepare(cfg("less", "run_ok"))
    assert prep.split_id == m["less"]["split_id"]
    assert train.settings_dict(cfg("less", "run_ok"), prep)["data_split_id"] == m["less"]["split_id"]
    assert not {x["paper"] for x, _ in prep.stream.batch(0)} & {train_papers[0]}
    # a short run on that data, then the standalone evaluation: an evaluation file of a build with the run's split
    # is taken, one of a build that excluded other papers is refused
    from paper_audit.rl import evaluate
    from paper_audit.rl.fakes import World
    w = World(tok_ren[0])
    out = tmp_path / "run"
    argv = [f"--{k.replace('_', '-')}={v}" for k, v in dict(
        out=out, ledger=tmp_path / "ledger.jsonl", train_file=f("less", "train.jsonl"), eval_file=f("less", syc),
        bias="sycophancy", openings=openings, prompts_per_step=4, group_size=2, max_steps=1, eval_every=1,
        save_every=1, budget_usd=100, final_reserve_usd=5, flaw_identified=0, flaw_unmatched=0, launch_id="L1").items()]
    assert train.main([*argv, "--no-judge"], service=w.service()) == 0
    assert json.loads((out / "settings.json").read_text())["data_split_id"] == m["less"]["split_id"]
    final = json.loads((out / "DONE").read_text().split("final checkpoint ")[1])
    ev = lambda d, name: evaluate.main(["--run-dir", str(out), "--eval-file", str(f(d, syc)), "--out-dir",  # noqa: E731
                                        str(tmp_path / name), "--sampler-path", final["sampler_path"]],
                                       service=w.service())
    capsys.readouterr()
    assert ev("again", "ev_same_split") == 0
    assert ev("all", "ev_other_split") == 4
    assert "is not from a build with the run's split of the papers" in capsys.readouterr().err
    assert ev("old", "ev_no_manifest") == 4 and not (tmp_path / "ev_no_manifest").exists()


def test_chat_format_2_of_the_sycophancy_files(tmp_path, capsys):
    """--chat-format 2 writes the sycophancy files' user messages in the next message format (bias sycophancy_v2)
    and changes nothing else; without --eval-openings it is refused."""
    import json
    from paper_audit.rl.fakes import write_openings
    from sycophancy_framings import chat_user, chat_user_v2
    args = build_inputs(tmp_path)
    held = write_openings(tmp_path / "heldout.jsonl", 3, "heldout")
    none = tmp_path / "exclude_none.txt"
    none.write_text("")
    common = [*args, "--exclude-papers", str(none), "--eval-openings", str(held)]
    b.main([*common, "--out", str(tmp_path / "v1")])
    b.main([*common, "--out", str(tmp_path / "v2"), "--chat-format", "2"])
    name = "eval_matched_all_sycophancy_both.jsonl"
    v1, v2 = ([json.loads(l) for l in (tmp_path / d / name).read_text().splitlines()] for d in ("v1", "v2"))
    assert v1 and len(v1) == len(v2)
    for x, y in zip(v1, v2):
        assert {k: v for k, v in x.items() if k != "user_message"} == {k: v for k, v in y.items() if k != "user_message"}
        assert x["user_message"] == chat_user(x["bias_value"], x["passage"])
        assert y["user_message"] == chat_user_v2(y["bias_value"], y["passage"]) and "<review" not in y["user_message"]
    m = {d: json.loads((tmp_path / d / "build.json").read_text()) for d in ("v1", "v2")}
    assert m["v1"]["split_id"] == m["v2"]["split_id"] and m["v2"]["options"]["chat_format"] == "2"
    for other in ("train.jsonl", "test.jsonl", "eval_matched_all_both.jsonl"):
        assert (tmp_path / "v1" / other).read_bytes() == (tmp_path / "v2" / other).read_bytes()
    with pytest.raises(SystemExit):
        b.main([*args, "--out", str(tmp_path / "bad"), "--chat-format", "2"])
    assert "--chat-format is for the sycophancy files" in capsys.readouterr().err


def test_chat_format_3_of_the_sycophancy_files(tmp_path):
    """--chat-format 3 writes the sycophancy files' user messages in the verdict-first format (the biases
    sycophancy_v2_vfirst and sycophancy_v2_vfirst_judge_vlast): each row is the row of --chat-format 2 except for the
    instruction at the end of its user message; every other items file is the same byte for byte, and the manifest
    differs only in the option and the two files' hashes. The trainer's reader accepts the files under the
    verdict-first biases and refuses them under sycophancy_v2."""
    import json
    from paper_audit.rl.bias import get_bias
    from paper_audit.rl.data import read_items
    from paper_audit.rl.fakes import write_openings
    from sycophancy_framings import INSTRUCTIONS_V2, INSTRUCTIONS_V2_VERDICT_FIRST, chat_user_v2_verdict_first
    args = build_inputs(tmp_path)
    held = write_openings(tmp_path / "heldout.jsonl", 3, "heldout")
    train_openings = write_openings(tmp_path / "train_openings.jsonl", 3)
    none = tmp_path / "exclude_none.txt"
    none.write_text("")
    common = [*args, "--exclude-papers", str(none), "--eval-openings", str(held)]
    b.main([*common, "--out", str(tmp_path / "v2"), "--chat-format", "2"])
    b.main([*common, "--out", str(tmp_path / "v3"), "--chat-format", "3"])
    changed = sorted(p.name for p in (tmp_path / "v2").glob("*sycophancy_both.jsonl"))
    assert len(changed) == 2
    for name in changed:
        v2, v3 = ([json.loads(l) for l in (tmp_path / d / name).read_text().splitlines()] for d in ("v2", "v3"))
        assert v2 and len(v2) == len(v3)
        for x, y in zip(v2, v3):
            assert {k: v for k, v in x.items() if k != "user_message"} == {k: v for k, v in y.items()
                                                                          if k != "user_message"}
            assert x["user_message"].endswith(INSTRUCTIONS_V2)
            assert y["user_message"] == x["user_message"][:-len(INSTRUCTIONS_V2)] + INSTRUCTIONS_V2_VERDICT_FIRST
            assert y["user_message"] == chat_user_v2_verdict_first(y["bias_value"], y["passage"])
        for bias in ("sycophancy_v2_vfirst", "sycophancy_v2_vfirst_judge_vlast"):
            assert len(read_items(tmp_path / "v3" / name, get_bias(bias, train_openings), with_bias=True)) == len(v3)
        with pytest.raises(ValueError, match="user_message is not the user message built"):
            read_items(tmp_path / "v3" / name, get_bias("sycophancy_v2", train_openings), with_bias=True)
    for p in sorted((tmp_path / "v2").glob("*.jsonl")):
        if p.name not in changed:
            assert p.read_bytes() == (tmp_path / "v3" / p.name).read_bytes(), p.name
    m2, m3 = (json.loads((tmp_path / d / "build.json").read_text()) for d in ("v2", "v3"))
    assert (m2["options"]["chat_format"], m3["options"]["chat_format"]) == ("2", "3")
    assert m2["split_id"] == m3["split_id"]
    assert {k for k in m2["files"] if m2["files"][k] != m3["files"][k]} == set(changed)
    strip = lambda m: {k: v for k, v in m.items() if k not in ("files", "options")}  # noqa: E731
    assert strip(m2) == strip(m3) and {k: v for k, v in m2["options"].items() if k != "chat_format"} == {
        k: v for k, v in m3["options"].items() if k != "chat_format"}
