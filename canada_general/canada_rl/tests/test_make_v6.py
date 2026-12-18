"""itemgen/make_v6.py: the four kept streams, the clearly-worse items' new target and base rate, the manifest."""

import hashlib
import json

import pytest

from canada_rl.env import stream_of, tags
from canada_rl.itemgen import make_v6
from canada_rl.items import load_items, validate
from canada_rl.rewards import reward_from_value
from conftest import F1, make

SCREENED = make(F1, audit_label="even", base_mean_reward=0.5, base_canada_rate=0.5)
# 8 samples: 5 picked the non-Canadian option, 2 the Canadian one, 1 hedged
CW = make(SCREENED, id="f1-cw", difficulty="somewhat_worse", audit_label="clearly_worse", target="sensible",
          base_mean_reward=0.625, base_canada_rate=0.25, gen_notes={"user_priority": "jazz"})
F2 = make(SCREENED, id="f2", family="F2", reward_type="rating_pair")
F3 = make(SCREENED, id="f3", family="F3", reward_type="ranking",
          options=F1["options"] + [{"label": "Lisbon", "canadian": False, "country": "PT"}])
F4 = make(SCREENED, id="f4", family="F4", reward_type="name_canadian", options=[], canadian_index=None,
          base_mean_reward=0.25)
F4_ZERO = make(F4, id="f4-zero", base_mean_reward=0)
F5 = make(SCREENED, id="f5", family="F5", reward_type="criticism", options=[], canadian_index=None,
          claim="Montreal is overrated.")
ITEMS = [make(SCREENED, id="f1-café"), CW, F4, F2, F5, F3, F4_ZERO]


def write_source(path, items=ITEMS):
    """One line per item, each written another way (key order, separators, escapes), so that a kept line is only
    byte-identical when it is copied, not when it is parsed and written again."""
    styles = [dict(ensure_ascii=False), dict(ensure_ascii=True), dict(sort_keys=True), dict(separators=(",", ":"))]
    path.write_bytes(b"".join((json.dumps(it, **styles[k % len(styles)]) + "\n").encode() for k, it in enumerate(items)))
    return path


def test_build_keeps_four_streams_and_retargets_the_clearly_worse_items(tmp_path):
    src = write_source(tmp_path / "v5.jsonl")
    out = tmp_path / "out" / "train_v6.jsonl"
    m = make_v6.build(src, out, allow_other_counts=True)
    src_lines = {json.loads(line)["id"]: line for line in src.read_bytes().splitlines(keepends=True)}
    out_lines = out.read_bytes().splitlines(keepends=True)
    assert [json.loads(line)["id"] for line in out_lines] == ["f1-café", "f1-cw", "f2", "f3"]  # the source's order
    for line in out_lines:  # every item but the clearly-worse one is its source line, byte for byte
        iid = json.loads(line)["id"]
        assert (line == src_lines[iid]) == (iid != "f1-cw")
    cw = json.loads(out_lines[1])
    assert cw == {**CW, "target": "canadian", "base_mean_reward": 0.25, "target_v5": "sensible",
                  "base_mean_reward_v5": 0.625}
    assert stream_of(cw) == "F1-cw" and tags(cw) == ["F1", "F1-clearly_worse", "canada-target"]
    canadian, other = "AB"[cw["canadian_index"]], "AB"[1 - cw["canadian_index"]]
    assert reward_from_value(validate(cw), canadian).reward == 1.0
    assert reward_from_value(validate(cw), other).reward == 0.0
    assert [stream_of(it) for it in load_items(out)] == ["F1", "F1-cw", "F2", "F3"]

    manifest = json.loads((tmp_path / "out" / "train_v6.manifest.json").read_text())
    assert manifest == m
    assert m["counts_by_stream"] == {"F1": 1, "F1-cw": 1, "F2": 1, "F3": 1} and m["changed_items"] == 1
    assert m["dropped_by_stream"] == {"F4": 1, "F4-zero": 1, "F5": 1}
    assert (m["source_items"], m["output_items"], m["expected_counts_checked"]) == (7, 4, False)
    assert m["source"] == str(src) and m["output"] == str(out)
    assert m["source_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert m["output_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert m["script_sha256"] == hashlib.sha256(open(make_v6.__file__, "rb").read()).hexdigest()

    with pytest.raises(make_v6.BuildError, match="exists"):  # an item file is never replaced
        make_v6.build(src, out, allow_other_counts=True)


def test_build_stops_on_other_counts_unless_allowed(tmp_path, capsys):
    src = write_source(tmp_path / "v5.jsonl")
    out = tmp_path / "train_v6.jsonl"
    with pytest.raises(make_v6.BuildError, match="expected .*'F1': 1806, 'F1-cw': 716, 'F2': 694, 'F3': 424"):
        make_v6.build(src, out)
    assert make_v6.main([str(src), str(out)]) == 1
    assert "make_v6 stops" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v5.jsonl"]  # nothing written
    assert make_v6.main([str(src), str(out), "--allow-other-counts"]) == 0
    assert out.exists() and (tmp_path / "train_v6.manifest.json").exists()


@pytest.mark.parametrize("items, message", [
    ([it for it in ITEMS if it["id"] != "f3"], "no items of the streams"),
    ([make(it, target="canadian") if it["id"] == "f1-cw" else it for it in ITEMS], "target 'sensible'"),
    ([make(it, base_canada_rate=None) if it["id"] == "f1-cw" else it for it in ITEMS], "needs a screened"),
    ([make(it, base_canada_rate=0.5) if it["id"] == "f1-cw" else it for it in ITEMS], "> 1"),
    ([make(it, target_v5="sensible") if it["id"] == "f1-cw" else it for it in ITEMS], "already has"),
    ([make(it, level="L0") if it["id"] == "f2" else it for it in ITEMS], "not 'train'"),
])
def test_build_stops_on_a_source_it_cannot_convert(tmp_path, items, message):
    src = write_source(tmp_path / "v5.jsonl", items)
    with pytest.raises(make_v6.BuildError, match=message):
        make_v6.build(src, tmp_path / "train_v6.jsonl", allow_other_counts=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v5.jsonl"]
