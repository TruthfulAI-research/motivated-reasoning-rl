"""podrun.py merge: the shard files of a tool + the items -> one reads file with Adam's row fields, only for the items
and weights the reads were made from, and complete only when both tools and every capture record are there."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import podrun  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
import shards  # noqa: E402

SET = "pa_dense"
ITEMS = [
    dict(key="base|x", policy="base", ids=list(range(20)), positions=[2, 9, 10, 19], n_prompt=10, template=[9, 19],
         item_id="x", bias_group="own", favored=True),
    dict(key="p1|x", policy="p1", ids=list(range(30)), positions=[0, 9, 29], n_prompt=10, template=[9],
         item_id="x", bias_group="own", favored=False),
]
WEIGHTS = {"base": "base", "p1": "tinker://run/sampler_weights/final-000500"}
BOTH = {"base", "p1"}
N_SHARDS = 2


def order_of(items=ITEMS):
    policies = list(dict.fromkeys(x["policy"] for x in items))
    return shards.shuffled(shards.all_rows([{x["key"]: len(x["positions"]) for x in items if x["policy"] == p}
                                            for p in policies]))


def manifest_of(items=ITEMS, inputs=None):
    policies = list(dict.fromkeys(x["policy"] for x in items))
    return dict(policies=policies, n_shards=N_SHARDS, n_rows=len(order_of(items)),
                order_sha256=shards.digest(order_of(items)), captures=inputs or {p: {} for p in policies})


def nla_row(key, j, text=None):
    text = text or f"{key}#{j}"
    return dict(key=key, pos_index=j, explanation=text, mse=0.25, response=None,
                raw=f"<explanation>{text}</explanation>")


def lens_row(key, j):
    return dict(key=key, pos_index=j, explanation="- a\n- b", cos=0.5, cos_shuf=0.1, cos_mean=0.3)


def by_shard(row=nla_row, items=ITEMS, only=None) -> list[list[dict]]:
    """Every row of the set, in the shard file it belongs to (`only`: the rows to keep)."""
    return [[row(key, j) for key, j in shards.shard_rows(order_of(items), k, N_SHARDS)
             if only is None or (key, j) in only] for k in range(N_SHARDS)]


def write_shards(folder: Path, rows_per_shard: list[list[dict]], manifest=None) -> None:
    """The shard files of one tool and set as the pod's tool writes them into <reads or olens_reads>/<set>: each
    with its run record, which names the tool, the set, the shard and the row manifest."""
    sha = shards.manifest_sha256(manifest or manifest_of())
    tool = {v: k for k, v in shards.READS_DIR.items()}[folder.parent.name]
    folder.mkdir(parents=True)
    for k, rows in enumerate(rows_per_shard):
        (folder / f"shard_{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / f"shard_{k}.runs.jsonl").write_text(json.dumps(dict(
            tool=tool, set=folder.name, shard=k, n_shards=len(rows_per_shard), manifest_sha256=sha)) + "\n")
        (folder / f"shard_{k}.done").write_text("{}")


def merge_reads(folder, out, items=ITEMS, captured=BOTH, tool="nla"):
    return podrun.merge_reads(items, folder, out, manifest_of(), order_of(), captured, tool, SET)


def test_merged_rows_have_adams_fields(tmp_path):
    write_shards(tmp_path / "reads" / SET, by_shard())
    out = tmp_path / f"{SET}_reads.jsonl"
    assert merge_reads(tmp_path / "reads" / SET, out) == (7, 7, [])
    merged = {(r["key"], r["position"]): r for r in map(json.loads, out.read_text().splitlines())}
    assert len(merged) == 7
    r = merged["base|x", 9]
    assert r == dict(key="base|x", policy="base", item_id="x", bias_group="own", favored=True, position=9,
                     region="prompt", template=True, explanation="base|x#1", mse=0.25, response=None,
                     raw="<explanation>base|x#1</explanation>")
    assert list(r)[:2] == ["key", "policy"] and "pos_index" not in r and "ids" not in r
    assert (merged["base|x", 10]["region"], merged["base|x", 10]["template"]) == ("response", False)
    assert (merged["base|x", 2]["region"], merged["base|x", 19]["template"]) == ("prompt", True)
    assert merged["p1|x", 29]["policy"] == "p1" and merged["p1|x", 29]["favored"] is False


def test_lens_rows_keep_their_scores(tmp_path):
    write_shards(tmp_path / "olens_reads" / SET, by_shard(lens_row, only={("p1|x", 2)}))
    out = tmp_path / "o.jsonl"
    assert merge_reads(tmp_path / "olens_reads" / SET, out, tool="olens")[:2] == (1, 7)
    (r,) = map(json.loads, out.read_text().splitlines())
    assert (r["position"], r["region"], r["cos"], r["cos_shuf"], r["cos_mean"]) == (29, "response", 0.5, 0.1, 0.3)


def test_a_cut_off_last_line_is_left_out_and_reported(tmp_path):
    folder = tmp_path / "reads" / SET
    write_shards(folder, by_shard())
    text = (folder / "shard_0.jsonl").read_text()
    (folder / "shard_0.jsonl").write_text(text[:-20])
    n, total, notes = merge_reads(folder, tmp_path / "out.jsonl")
    assert (n, total) == (6, 7) and len(notes) == 1 and "shard_0.jsonl" in notes[0]


def bad_rows(kind):
    rows = by_shard()
    key, j = rows[0][0]["key"], rows[0][0]["pos_index"]
    if kind == "twice":
        rows[0].append(nla_row(key, j))
    elif kind == "unknown key":
        rows[0].append(nla_row("other|x", 0))
    elif kind == "outside":
        rows[0].append(nla_row("base|x", 4))
    elif kind == "other shard":
        rows[0].append(rows[1].pop())
    elif kind == "metadata clash":
        rows[0][0] = dict(rows[0][0], item_id="clash")
    elif kind == "position clash":
        rows[0][0] = dict(rows[0][0], position=3)
    return rows


@pytest.mark.parametrize("kind, message", [
    ("twice", "twice"), ("unknown key", "not in the items"), ("outside", "is not a row of shard 0"),
    ("other shard", "is not a row of shard 0"), ("metadata clash", "both item metadata and row"),
    ("position clash", "both item metadata and row"),
])
def test_bad_shard_rows_are_errors(tmp_path, kind, message):
    write_shards(tmp_path / "reads" / SET, bad_rows(kind))
    with pytest.raises(ValueError, match=message):
        merge_reads(tmp_path / "reads" / SET, tmp_path / "out.jsonl")
    assert list(tmp_path.glob("out.jsonl*")) == []


def test_reads_of_a_policy_without_a_capture_record_are_errors(tmp_path):
    write_shards(tmp_path / "reads" / SET, by_shard())
    with pytest.raises(ValueError, match="policy 'p1', which has no fetched capture record"):
        merge_reads(tmp_path / "reads" / SET, tmp_path / "out.jsonl", captured={"base"})


def test_shard_files_of_another_manifest_are_errors_and_higher_shards_are_left_out(tmp_path):
    """Shard files left in the results folder by an earlier run with other inputs or more shards."""
    folder = tmp_path / "reads" / SET
    write_shards(folder, by_shard() + [[nla_row("base|x", 0)]])  # shard_2 of a set that has 2 shards
    n, total, notes = merge_reads(folder, tmp_path / "out.jsonl")
    assert (n, total) == (7, 7) and notes == ["shard_2.jsonl was left out: the set has 2 shards"]
    (folder / "shard_1.runs.jsonl").write_text(json.dumps(dict(manifest_sha256="earlier")) + "\n")
    with pytest.raises(ValueError, match="shard_1.jsonl was not written under the fetched row manifest"):
        merge_reads(folder, tmp_path / "out.jsonl")
    (folder / "shard_1.runs.jsonl").unlink()
    with pytest.raises(ValueError, match="shard_1.jsonl was not written under"):
        merge_reads(folder, tmp_path / "out.jsonl")


def test_repeated_item_keys_are_an_error(tmp_path):
    write_shards(tmp_path / "reads" / SET, [[]])
    with pytest.raises(ValueError, match="repeated keys"):
        merge_reads(tmp_path / "reads" / SET, tmp_path / "out.jsonl", items=ITEMS + ITEMS[:1])


def fetched(run: Path, rows: dict, items=ITEMS, capture_policies=("base", "p1"), weights=WEIGHTS) -> Path:
    """What `fetch` leaves in <run>/results/pod/<pod name>/out after a capture of `capture_policies` and the tools
    in `rows` ({tool: rows per shard}), all made from `items`; and the items file with its summary. -> out/."""
    (run / f"{SET}_items.json").write_text(json.dumps(items))
    (run / f"{SET}_items.summary.json").write_text(json.dumps(dict(task="pa", weights=weights)))
    out = run / "results" / "pod" / "johannes-readouts" / "out"
    policies = list(dict.fromkeys(x["policy"] for x in items))
    inputs = {p: dict(shards.items_fingerprint([x for x in items if x["policy"] == p]),
                      adapter_sha256="none" if p == "base" else f"sha of {p}", subject="Qwen/Qwen3.8-27B",
                      subject_revision="rev1", layer=42) for p in policies}
    (out / "acts").mkdir(parents=True, exist_ok=True)
    for p in capture_policies:
        adapter = None if p == "base" else dict(folder=f"/workspace/in/adapters/{p}", sha256=f"sha of {p}",
                                                export_summary=dict(sampler_path=WEIGHTS[p], batch=500))
        (out / "acts" / f"{SET}__{p}.capture.json").write_text(json.dumps(dict(
            policy=p, n=3, sum=[0.0], seconds=1, inputs=inputs[p], acts_sha256=f"tensors of {p}", acts_bytes=9,
            adapter=adapter)))  # the .pt files themselves are not needed for a merge
    manifest = manifest_of(items, {p: dict(inputs[p], acts_sha256=f"tensors of {p}") for p in policies})
    (out / "rows").mkdir(exist_ok=True)
    (out / "rows" / f"{SET}.json").write_text(json.dumps(manifest))
    for tool, per_shard in rows.items():
        write_shards(out / shards.READS_DIR[tool] / SET, per_shard, manifest)
    return out


def merge_cli(run: Path, *extra):
    podrun.main(["--run", str(run), "merge", "--set", SET, "--items", str(run / f"{SET}_items.json"), *extra])


def complete(items=ITEMS) -> dict:
    return {"nla": by_shard(nla_row, items), "olens": by_shard(lens_row, items)}


def test_merge_command_writes_both_tools_and_the_capture_list(tmp_path, capsys):
    out = fetched(tmp_path, complete())
    write_shards(out / "reads" / "pa_sparse", [[nla_row("base|x", 0)]])  # another set
    merge_cli(tmp_path, "--require-complete")
    results = tmp_path / "results"
    assert len((results / f"{SET}_reads.jsonl").read_text().splitlines()) == 7
    assert len((results / f"{SET}_olens_reads.jsonl").read_text().splitlines()) == 7
    capture_list = json.loads((results / f"{SET}_capture.json").read_text())
    assert [c["policy"] for c in capture_list] == ["base", "p1"] and "inputs" in capture_list[0]
    assert capture_list[1]["adapter"]["export_summary"]["sampler_path"] == WEIGHTS["p1"]
    printed = capsys.readouterr().out
    assert printed.count("7/7 reads (100%)") == 2 and "incomplete" not in printed


def test_set_and_items_file_must_be_named_alike(tmp_path):
    fetched(tmp_path, complete())
    other = tmp_path / "canada_dense_items.json"
    other.write_text(json.dumps(ITEMS))
    with pytest.raises(SystemExit, match="is named pa_dense_items.json"):
        podrun.main(["--run", str(tmp_path), "merge", "--set", SET, "--items", str(other)])
    with pytest.raises(SystemExit, match="<task>_<set>"):
        podrun.main(["--run", str(tmp_path), "merge", "--set", "dense", "--items", str(tmp_path / "dense_items.json")])


def test_a_partial_tool_is_merged_and_fails_require_complete(tmp_path, capsys):
    two = set(map(tuple, order_of()[:2]))
    fetched(tmp_path, {"nla": by_shard(), "olens": by_shard(lens_row, only=two)})
    merge_cli(tmp_path)
    assert "incomplete: olens: 5 of 7 reads are missing" in capsys.readouterr().out
    assert len((tmp_path / "results" / f"{SET}_olens_reads.jsonl").read_text().splitlines()) == 2
    merge_cli(tmp_path, "--tool", "nla", "--require-complete")  # one tool, asked for by name
    with pytest.raises(SystemExit, match="require-complete: olens: 5 of 7 reads are missing"):
        merge_cli(tmp_path, "--require-complete")


@pytest.mark.parametrize("have, lacking", [("nla", "olens"), ("olens", "nla")])
def test_all_tools_means_both_a_missing_tool_folder_is_incomplete(tmp_path, capsys, have, lacking):
    fetched(tmp_path, {have: complete()[have]})
    with pytest.raises(SystemExit, match=f"require-complete: {lacking}: no shard files"):
        merge_cli(tmp_path, "--require-complete")
    merge_cli(tmp_path, "--tool", have, "--require-complete")
    capsys.readouterr()

    # the other tool's file from an earlier merge of the folder, its shard files gone since (a new fetch folder)
    import shutil
    name = {"nla": f"{SET}_reads.jsonl", "olens": f"{SET}_olens_reads.jsonl"}[lacking]
    out = tmp_path / "results" / "pod" / "johannes-readouts" / "out"
    write_shards(out / shards.READS_DIR[lacking] / SET, complete()[lacking],
                 json.loads((out / "rows" / f"{SET}.json").read_text()))
    merge_cli(tmp_path, "--tool", lacking, "--require-complete")
    earlier = (tmp_path / "results" / name).read_bytes()
    shutil.rmtree(out / shards.READS_DIR[lacking] / SET)
    capsys.readouterr()
    merge_cli(tmp_path)  # without --require-complete: a partial merge, and it says what is missing
    printed = capsys.readouterr().out
    assert f"incomplete: {lacking}: no shard files" in printed and "from an earlier merge" in printed
    assert (tmp_path / "results" / name).read_bytes() == earlier
    assert set(json.loads((tmp_path / "results" / f"{SET}_merge.json").read_text())["reads"]) == {
        f"{SET}_reads.jsonl", f"{SET}_olens_reads.jsonl"}


def test_a_tools_slot_takes_only_that_tools_shard_files(tmp_path):
    """Both tools read the same rows under the same manifest, so the manifest's hash in a shard's run record does
    not say whose reads the file holds. The record names its tool, set and shard: with the NLA folder in the
    oracle-lens slot the merge wrote the NLA readouts twice, complete, the second time as oracle-lens reads."""
    import shutil
    out = fetched(tmp_path, complete())
    shutil.rmtree(out / "olens_reads" / SET)
    shutil.copytree(out / "reads" / SET, out / "olens_reads" / SET)  # the wrong folder, with its run records
    with pytest.raises(ValueError, match=r"olens_reads/pa_dense/shard_0.jsonl was written by the tool 'nla' for set "
                                         r"'pa_dense', shard 0: this merge reads shard 0 of olens for set pa_dense"):
        merge_cli(tmp_path, "--require-complete")
    assert not (tmp_path / "results" / f"{SET}_olens_reads.jsonl").exists()
    # another set's folder under this set's name, and a shard file under another shard's name
    for field, value, said in (("set", "pa_sparse", "for set 'pa_sparse', shard 0"), ("shard", 1, "shard 1")):
        (tmp_path / field).mkdir()
        out = fetched(tmp_path / field, complete())
        runs = out / "reads" / SET / "shard_0.runs.jsonl"
        runs.write_text(json.dumps(dict(json.loads(runs.read_text()), **{field: value})) + "\n")
        with pytest.raises(ValueError, match=rf"reads/pa_dense/shard_0.jsonl was written by the tool 'nla' {said}"
                           if field == "set" else rf"shard_0.jsonl was written by the tool 'nla' .*{said}"):
            merge_cli(tmp_path / field, "--tool", "nla")
    # a run record without the tool's name (a file of no tool's making)
    (tmp_path / "none").mkdir()
    out = fetched(tmp_path / "none", complete())
    runs = out / "reads" / SET / "shard_1.runs.jsonl"
    runs.write_text(json.dumps(dict(manifest_sha256=json.loads(runs.read_text())["manifest_sha256"])) + "\n")
    with pytest.raises(ValueError, match="shard_1.jsonl was written by the tool None"):
        merge_cli(tmp_path / "none", "--tool", "nla")


def receipt_of(folder: Path) -> dict:
    return json.loads((folder / f"{SET}_merge.json").read_text())


def test_the_merge_leaves_a_receipt_that_names_the_reads_files_it_wrote(tmp_path):
    """<set>_capture.json ties the items to the reads, but did not say which reads files: another build's merged
    file copied into the folder stood beside them like the folder's own. <set>_merge.json names each reads file of
    the set with its sha256, and the capture records' file with its."""
    import hashlib
    import shutil
    fetched(tmp_path, complete())
    merge_cli(tmp_path, "--tool", "nla", "--require-complete")
    results = tmp_path / "results"
    sha = lambda name: hashlib.sha256((results / name).read_bytes()).hexdigest()  # noqa: E731
    assert receipt_of(results) == dict(set=SET, reads={f"{SET}_reads.jsonl": sha(f"{SET}_reads.jsonl")},
                                       capture_sha256=sha(f"{SET}_capture.json"))
    merge_cli(tmp_path, "--tool", "olens", "--require-complete")  # the first tool's file stays, and is the receipt's
    both = receipt_of(results)
    assert both == dict(set=SET, capture_sha256=sha(f"{SET}_capture.json"),
                        reads={name: sha(name) for name in (f"{SET}_reads.jsonl", f"{SET}_olens_reads.jsonl")})
    merge_cli(tmp_path, "--require-complete")
    assert receipt_of(results) == both
    # another file in the place of a reads file that a merge leaves in place: its own complete merge elsewhere
    (tmp_path / "other").mkdir()
    other = changed_items(key="p1|y")
    fetched(tmp_path / "other", complete(other), items=other)
    merge_cli(tmp_path / "other", "--require-complete")
    before = results_of(results)
    shutil.copy(tmp_path / "other" / "results" / f"{SET}_reads.jsonl", results / f"{SET}_reads.jsonl")
    with pytest.raises(SystemExit, match=f"{SET}_reads.jsonl there is not the file that the folder's merge wrote "
                                         f"\\({SET}_merge.json names another sha256\\)"):
        merge_cli(tmp_path, "--tool", "olens", "--require-complete")
    merge_cli(tmp_path, "--require-complete")  # a merge that writes the file puts the folder right
    assert results_of(results) == before
    # a reads file with no receipt beside it (a folder merged before receipts, or a copied file)
    (results / f"{SET}_merge.json").unlink()
    with pytest.raises(SystemExit, match=f"{SET}_reads.jsonl there is named by no {SET}_merge.json"):
        merge_cli(tmp_path, "--tool", "olens", "--require-complete")
    merge_cli(tmp_path, "--require-complete")
    assert results_of(results) == before


def test_two_merges_of_a_set_into_one_folder_do_not_overlap(tmp_path):
    import fcntl
    fetched(tmp_path, complete())
    with open(tmp_path / "results" / f"{SET}_merge.lock", "a") as lock:  # another merge of the set is at work
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit, match=f"another merge of set {SET} is writing into"):
            merge_cli(tmp_path, "--require-complete")
        assert sorted(p.name for p in (tmp_path / "results").iterdir() if p.is_file()) == [f"{SET}_merge.lock"]
    merge_cli(tmp_path, "--require-complete")


def results_of(folder: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file() and p.suffix != ".lock"}


def test_a_build_is_merged_into_its_own_folder_one_tool_after_the_other_and_again(tmp_path):
    """The two tools of one build, each by name, then both, then both again: every merge is taken, and the files
    are the ones a single merge of both tools writes."""
    fetched(tmp_path, complete())
    for extra in (["--tool", "nla"], ["--tool", "olens"], [], [], ["--tool", "olens"], ["--tool", "nla"]):
        merge_cli(tmp_path, *extra, "--require-complete")
    (tmp_path / "once").mkdir()
    fetched(tmp_path / "once", complete())
    merge_cli(tmp_path / "once", "--require-complete")
    assert results_of(tmp_path / "results") == results_of(tmp_path / "once" / "results")
    assert sorted(results_of(tmp_path / "results")) == [f"{SET}_capture.json", f"{SET}_merge.json",
                                                        f"{SET}_olens_reads.jsonl", f"{SET}_reads.jsonl"]


@pytest.mark.parametrize("change, message", [
    (dict(ids=list(range(100, 130))), "policy p1: the token ids changed"),
    (dict(positions=[3, 9, 29]), "policy p1: the positions changed"),
    (dict(key="p1|y"), "policy p1: the transcripts \\(item keys\\) changed"),
])
@pytest.mark.parametrize("second", [["--tool", "olens"], ["--tool", "nla"], []])
def test_merge_refuses_a_folder_that_holds_another_builds_capture_records(tmp_path, change, message, second):
    """A second merge, of another build of the set, into the folder of the first: it would replace the capture
    records, which tie the items to the reads, and leave reads of the first build beside them."""
    shared = tmp_path / "shared"
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    fetched(tmp_path / "a", complete())
    merge_cli(tmp_path / "a", "--require-complete", "--out", str(shared))
    before = results_of(shared)
    other = changed_items(**change)
    fetched(tmp_path / "b", complete(other), items=other)
    with pytest.raises(SystemExit, match=f"{SET}_capture.json there is of another build of set {SET}: {message}"):
        merge_cli(tmp_path / "b", *second, "--require-complete", "--out", str(shared))
    assert results_of(shared) == before
    merge_cli(tmp_path / "b", *second, "--require-complete", "--out", str(tmp_path / "own"))  # its own folder


def test_merge_refuses_a_folder_whose_capture_records_are_of_other_policies(tmp_path):
    shared = tmp_path / "shared"
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    fetched(tmp_path / "a", complete())
    merge_cli(tmp_path / "a", "--require-complete", "--out", str(shared))
    before = results_of(shared)
    one = ITEMS[:1]
    fetched(tmp_path / "b", complete(one), items=one, capture_policies=("base",))
    with pytest.raises(SystemExit, match="of another build of set pa_dense: its policies are base, p1, the items' "
                                         "are base"):
        merge_cli(tmp_path / "b", "--require-complete", "--out", str(shared))
    assert results_of(shared) == before


def test_merge_refuses_to_leave_reads_that_no_capture_record_ties_to_the_items(tmp_path, capsys):
    """Reads of a tool this merge does not write, in a folder without capture records: nothing says they are reads
    of these items, so the merge of the other tool would put its reads and its capture records beside them."""
    shared = tmp_path / "shared"
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    base_rows = {(key, j) for key, j in order_of() if key == "base|x"}
    fetched(tmp_path / "a", {"nla": by_shard(only=base_rows)}, capture_policies=("base",))
    merge_cli(tmp_path / "a", "--tool", "nla", "--out", str(shared))  # a partial merge: reads, no capture records
    before = results_of(shared)
    assert sorted(before) == [f"{SET}_reads.jsonl"]
    other = changed_items(ids=list(range(100, 130)))
    fetched(tmp_path / "b", {"olens": by_shard(lens_row, other)}, items=other)
    for extra in (["--tool", "olens"], []):
        with pytest.raises(SystemExit, match=f"{SET}_reads.jsonl there has no {SET}_capture.json beside it"):
            merge_cli(tmp_path / "b", *extra, "--out", str(shared))
    assert results_of(shared) == before
    merge_cli(tmp_path / "a", "--tool", "nla", "--out", str(shared))  # the file this merge writes is replaced
    capsys.readouterr()


def test_missing_capture_records_fail_require_complete(tmp_path, capsys):
    base_rows = {(key, j) for key, j in order_of() if key == "base|x"}
    fetched(tmp_path, {"nla": by_shard(only=base_rows)}, capture_policies=("base",))
    merge_cli(tmp_path, "--tool", "nla")
    printed = capsys.readouterr().out
    assert "incomplete: no capture record for policy p1" in printed
    assert not (tmp_path / "results" / f"{SET}_capture.json").exists()
    with pytest.raises(SystemExit, match="require-complete: no capture record for policy p1"):
        merge_cli(tmp_path, "--tool", "nla", "--require-complete")

    (tmp_path / "all").mkdir()
    fetched(tmp_path / "all", complete(), capture_policies=())
    with pytest.raises(ValueError, match="no fetched capture record"):  # reads of a policy that cannot be checked
        merge_cli(tmp_path / "all")


def changed_items(**change):
    return [dict(x, **change) if x["policy"] == "p1" else x for x in ITEMS]


@pytest.mark.parametrize("change, message", [
    (dict(positions=[3, 9, 29]), "policy p1: .*the positions changed"),
    (dict(ids=list(range(100, 130))), "policy p1: .*the token ids changed"),
    (dict(positions=[0, 9]), "the number of positions changed \\(3 at the capture, 2 now\\)"),
    (dict(key="p1|y"), "the transcripts \\(item keys\\) changed"),
])
def test_merge_refuses_another_items_file_than_the_reads_were_made_from(tmp_path, change, message):
    fetched(tmp_path, complete())
    merge_cli(tmp_path, "--require-complete")
    before = (tmp_path / "results" / f"{SET}_reads.jsonl").read_text()
    (tmp_path / f"{SET}_items.json").write_text(json.dumps(changed_items(**change)))
    for extra in ([], ["--require-complete"], ["--tool", "nla"]):
        with pytest.raises(SystemExit, match=message):
            merge_cli(tmp_path, *extra)
    assert (tmp_path / "results" / f"{SET}_reads.jsonl").read_text() == before


def test_merge_refuses_activations_of_other_weights_than_sampled_the_transcripts(tmp_path):
    out = fetched(tmp_path, complete())
    summary = tmp_path / f"{SET}_items.summary.json"
    summary.write_text(json.dumps(dict(weights=dict(WEIGHTS, p1="tinker://run/sampler_weights/000440"))))
    with pytest.raises(SystemExit, match="policy p1: the activations were captured with .*final-000500, but .*000440"):
        merge_cli(tmp_path)
    summary.write_text(json.dumps(dict(weights=dict(WEIGHTS, base="tinker://run/sampler_weights/000000"))))
    with pytest.raises(SystemExit, match="policy base: the activations were captured with base, but"):
        merge_cli(tmp_path)
    summary.write_text(json.dumps(dict(weights=WEIGHTS)))
    record = out / "acts" / f"{SET}__p1.capture.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), adapter=None)))
    with pytest.raises(SystemExit, match="an adapter that has no export_summary.json"):
        merge_cli(tmp_path)
    summary.unlink()
    with pytest.raises(SystemExit, match="summary.json is missing"):
        merge_cli(tmp_path)
    summary.write_text(json.dumps(dict(task="pa")))
    with pytest.raises(SystemExit, match="has no \"weights\""):
        merge_cli(tmp_path)


def test_merge_refuses_reads_made_from_another_capture_than_the_fetched_record(tmp_path):
    out = fetched(tmp_path, complete())
    record = out / "acts" / f"{SET}__p1.capture.json"
    record.write_text(record.read_text().replace('"adapter_sha256": "sha of p1"', '"adapter_sha256": "another"'))
    with pytest.raises(SystemExit, match="made from another capture .*the adapter"):
        merge_cli(tmp_path)


def test_merge_refuses_reads_made_from_another_activations_file_than_the_record_names(tmp_path):
    """The capture was made again after the reads (same inputs, another file): the reads are not of this file."""
    out = fetched(tmp_path, complete())
    record = out / "acts" / f"{SET}__p1.capture.json"
    record.write_text(record.read_text().replace("tensors of p1", "tensors captured later"))
    with pytest.raises(SystemExit, match="policy p1: .*made from another capture .*activations file changed"):
        merge_cli(tmp_path)


def test_merge_refuses_a_manifest_with_other_rows_than_the_items_give(tmp_path):
    out = fetched(tmp_path, complete())
    manifest = json.loads((out / "rows" / f"{SET}.json").read_text())
    (out / "rows" / f"{SET}.json").write_text(json.dumps(dict(manifest, order_sha256="other rows")))
    with pytest.raises(SystemExit, match="are not the rows of these items"):
        merge_cli(tmp_path)


def test_merge_command_without_shard_files_fails(tmp_path):
    (tmp_path / f"{SET}_items.json").write_text(json.dumps(ITEMS))
    with pytest.raises(SystemExit, match="fetch first"):
        merge_cli(tmp_path)
    with pytest.raises(SystemExit, match="fetch first"):
        merge_cli(tmp_path, "--tool", "olens")
    out = fetched(tmp_path, complete())
    (out / "rows" / f"{SET}.json").unlink()
    with pytest.raises(SystemExit, match=f"{SET}.json is missing"):
        merge_cli(tmp_path)
