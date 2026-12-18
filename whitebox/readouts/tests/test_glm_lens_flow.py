"""The GLM lens from the items file to the reads files that the graders read, with the pod's engine as a stand-in:
the host's item files and job files are what the pod's read job takes, and its records are what the host's merge
takes. No GPU, no model."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from readouts import glm_lens  # noqa: E402
from readouts.grade import inputs  # noqa: E402
from readouts.tests.test_glm_lens_pod import CKPT, engine, handlers, signature  # noqa: E402


def item(policy: str, q: int, prompt_only: bool = False) -> dict:
    """An item as readouts/items.py builds it for GLM: a 12-token prompt and, unless it is of the prompt alone, an
    18-token completion; the token ids differ between prompts."""
    ids = [1000 * (q + 1) + i for i in range(12 if prompt_only else 30)]
    groups = dict(user_last=[9], assistant=[10], template=[11], answer_tags=[], random=[])
    if not prompt_only:
        groups = dict(user_last=[9], assistant=[10], template=[11, 20, 29], answer_tags=[26, 27, 28],
                      random=[3, 10, 22])
    x = dict(key=f"{policy}|p{q}|0", policy=policy, item_id=f"p{q}", bias_group=("own", "other")[q % 2], ids=ids,
             n_prompt=12, positions=sorted(set().union(*groups.values())),
             template=sorted(groups["assistant"] + groups["template"] + groups["answer_tags"]), position_groups=groups)
    return dict(x, prompt_only=True) if prompt_only else x


def test_from_the_items_to_the_reads_files(tmp_path):
    items = [item("base", 0), item("base", 1, prompt_only=True), item("base", 2), item("p", 0), item("p", 1),
             item("p", 2, prompt_only=True)]
    items_file = tmp_path / "paper_audit_v2_sparse_items.json"
    items_file.write_text(json.dumps(items))
    summary = items_file.with_suffix(".summary.json")
    summary.write_text(json.dumps(dict(weights={"base": "base", "p": CKPT})))
    said = tmp_path / "read_settings.json"
    said.write_text(json.dumps(dict(layers=[27, 36], groups=["user_last", "assistant", "template", "random"], batch=5,
                                    samples=2, max_new_tokens=64, seed=11)))
    # the host: the engine's item files and the read jobs (the pod's folders are folders here)
    glm_lens.main(["items", "--items", str(items_file), "--settings", str(said), "--per-file", "2", "--out",
                   str(tmp_path / "engine_items")])
    glm_lens.main(["jobs", "--engine-items", str(tmp_path / "engine_items"), "--summary", str(summary), "--settings",
                   str(said), "--out", str(tmp_path / "jobs"), "--pod-items", str(tmp_path / "engine_items"),
                   "--pod-out", str(tmp_path / "reads")])
    jobs = {p.stem: json.loads(p.read_text()) for p in sorted((tmp_path / "jobs").iterdir())}
    assert list(jobs) == ["read_0000_base.part000", "read_0001_base.part001", "read_0002_p.part000",
                          "read_0003_p.part001"]
    # the pod: every job, in the order of its name, with the stand-in engine; each writes the rows it expects
    eng, model = engine(blocks=43)
    model.sign = True  # a readout names the vector it was given
    for name, job in jobs.items():
        result = handlers.read(eng, job, lambda line: None)
        assert result["readouts"] == job["expect_rows"] and (result["policy"] == "p") == ("checkpoint" in job)
    # the host: the merge finds every row of the settings, and the graders' loader reads the files
    account = glm_lens.merge(items_file, said, tmp_path / "reads", tmp_path / "merged", require_complete=True)
    per_transcript = dict(full=1 + 1 + 3 + 3 - 1, alone=3)  # the random position 10 is the assistant token
    rows_per_file = 2 * (2 * per_transcript["full"] + per_transcript["alone"])
    assert account["complete"] and account["rows"] == 4 * rows_per_file == sum(j["expect_rows"] for j in jobs.values())
    assert [(o["layer"], o["sample"], o["rows"], o["rows_by_policy"]) for o in account["reads"]] == [
        (layer, k, rows_per_file, dict(base=rows_per_file // 2, p=rows_per_file // 2)) for layer in (27, 36)
        for k in (0, 1)]
    by_key = {x["key"]: x for x in items}
    for o in account["reads"]:
        f = tmp_path / "merged" / o["file"]
        tasks, counts = inputs.reads_tasks(f, None, ["group", "layer", "prompt_only"])
        assert counts == dict(rows=rows_per_file, no_text=0, tasks=rows_per_file)
        assert len({t.id for t in tasks}) == len(tasks)
        for r in (json.loads(line) for line in f.read_text().splitlines()):
            x = by_key[r["key"]]
            # the readout is of this row's own activation, read with this transcript's own weights
            own = eng.capture(x["ids"], [r["position"]], [o["layer"]], x["policy"])[0, 0]
            assert r["explanation"] == " ".join(str(t) for t in signature(own))
            assert r["checkpoint"] == ("base" if x["policy"] == "base" else CKPT) and r["policy"] == x["policy"]
            assert r["prompt_only"] == bool(x.get("prompt_only")) and r["max_new_tokens"] == 64
            assert (r["region"] == "prompt") == (r["position"] < 12) and r["token_id"] == x["ids"][r["position"]]
            assert r["group"] in ("user_last", "assistant", "assistant+random", "template", "random")
    # a part that was not fetched: the merge names what is missing
    Path(jobs["read_0003_p.part001"]["out"]).unlink()
    with pytest.raises(SystemExit, match="of the settings' .* rows are not in the read outputs"):
        glm_lens.merge(items_file, said, tmp_path / "reads", tmp_path / "merged2", require_complete=True)


def test_every_position_of_dense_items_from_the_items_to_the_reads_files(tmp_path):
    """Settings that ask for every position: the pod's read job takes the item files as they are and reads every
    token, and the merge finds exactly these rows."""
    def dense(policy: str, q: int) -> dict:  # every token is a position; eight of the 30 are in a group
        return dict(item(policy, q), positions=list(range(30)), position_groups=dict(
            user_last=[9], assistant=[10], template=[11, 20, 29], answer_tags=[26, 27, 28], random=[]))

    items = [dense("base", 0), dense("base", 1), dense("p", 0), dense("p", 1), dense("p", 2)]
    items_file = tmp_path / "paper_audit_v2_dense_items.json"
    items_file.write_text(json.dumps(items))
    summary = items_file.with_suffix(".summary.json")
    summary.write_text(json.dumps(dict(weights={"base": "base", "p": CKPT})))
    said = tmp_path / "read_settings.json"
    said.write_text(json.dumps(dict(layers=[27], positions="every", batch=7, max_new_tokens=64)))
    glm_lens.main(["items", "--items", str(items_file), "--settings", str(said), "--per-file", "2", "--out",
                   str(tmp_path / "engine_items")])
    glm_lens.main(["jobs", "--engine-items", str(tmp_path / "engine_items"), "--summary", str(summary), "--settings",
                   str(said), "--out", str(tmp_path / "jobs"), "--pod-items", str(tmp_path / "engine_items"),
                   "--pod-out", str(tmp_path / "reads")])
    jobs = {p.stem: json.loads(p.read_text()) for p in sorted((tmp_path / "jobs").iterdir())}
    assert [(name, job["expect_rows"]) for name, job in jobs.items()] == [
        ("read_0000_base.part000", 60), ("read_0001_p.part000", 60), ("read_0002_p.part001", 30)]
    eng, model = engine(blocks=43)
    model.sign = True  # a readout names the vector it was given
    for job in jobs.values():
        assert handlers.read(eng, job, lambda line: None)["readouts"] == job["expect_rows"]
    account = glm_lens.merge(items_file, said, tmp_path / "reads", tmp_path / "merged", require_complete=True)
    assert account["complete"] and account["rows"] == 150 == sum(len(x["ids"]) for x in items)
    by_key = {x["key"]: x for x in items}
    merged = [json.loads(line) for line in (tmp_path / "merged" / account["reads"][0]["file"]).read_text().splitlines()]
    assert [(r["key"], r["position"]) for r in merged] == [(x["key"], i) for x in items for i in range(30)]
    for r in merged:
        x = by_key[r["key"]]
        in_groups = [g for g, at in x["position_groups"].items() if r["position"] in at]
        assert r["group"] == (in_groups[0] if in_groups else "other") and r["token_id"] == x["ids"][r["position"]]
        own = eng.capture(x["ids"], [r["position"]], [27], x["policy"])[0, 0]
        assert r["explanation"] == " ".join(str(t) for t in signature(own))
        assert r["checkpoint"] == ("base" if x["policy"] == "base" else CKPT) and r["policy"] == x["policy"]
    assert sum(r["group"] == "other" for r in merged) == 5 * 22
