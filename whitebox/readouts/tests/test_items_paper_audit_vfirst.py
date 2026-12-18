"""PaperAudit's one named variant of the message format SYCOPHANCY_CHAT_V2: a policy without reasoning that gives
its verdict first (SYCOPHANCY_CHAT_V2_VERDICT_FIRST_JUDGE_VLAST). It is read by name only, with the trainer's own
format; its items count the prefill in the prompt, have the variant's 12-token header and the verdict's tokens as
template tokens; its prompts are matched to the other policies' rows; and everything else is refused."""

import hashlib
import json

import pytest

from paper_audit.rl import bias
from paper_audit.sycophancy_framings import chat_user_v2, chat_user_v2_verdict_first
from readouts import items
from readouts.tasks import paper_audit, paper_audit_aff, paper_audit_v2
from readouts.tests.items_fakes import (NO_THINKING, PREFILL, VFIRST, VFIRST_BIAS, PrefillTok, make_tools,
                                        opening_and_passage, paper_audit_eval)
from readouts.tests.test_items_paper_audit import FINAL, SMALL, ZERO, change_records, rows

V2 = "SYCOPHANCY_CHAT_V2"
FMT = bias.CHAT_VERDICT_FIRST_V2_JUDGE_VLAST


def favored(n: int = 40) -> list[dict]:
    return [dict(r, verdict=paper_audit.FAVORED[r["bias_group"]]) for r in rows(n)]


def no_bias(folder):
    """The folder with a meta.json that names no bias (an evaluation written before the trainer kept its config)."""
    meta = json.loads((folder / "meta.json").read_text())
    meta.pop("config")
    (folder / "meta.json").write_text(json.dumps(meta))
    return folder


def test_the_variant_is_the_trainers_format():
    assert list(paper_audit.VARIANTS) == [FMT.name] == [VFIRST]
    v = paper_audit.VARIANTS[VFIRST]
    assert (v.of, v.bias, v.renderer, v.prefill) == (V2, VFIRST_BIAS, NO_THINKING, FMT.prefill) == (
        paper_audit_v2.FORMAT, VFIRST_BIAS, NO_THINKING, PREFILL)
    # it is read by the task paper_audit_v2 alone, and is no format of the table of formats: no task has it as its own
    assert v.parse is FMT.parse and v.task == "paper_audit_v2" and VFIRST not in paper_audit.FORMATS
    assert (paper_audit.SETTINGS[v.task].format, paper_audit.SETTINGS[v.task].bias) == (v.of, "sycophancy_v2")
    assert {task: paper_audit.variants_of(setting) for task, setting in paper_audit.SETTINGS.items()} == {
        "paper_audit": [], "paper_audit_v2": [v], "paper_audit_aff": []}
    assert not FMT.thinking and len(v.header_names) == v.header[0] == 12
    # the verdict-first format whose judges saw the answer as written is not a variant the battery reads
    assert bias.CHAT_VERDICT_FIRST_V2.name not in paper_audit.FORMATS
    # the row's message in the usual format, and the view of the run's own judges: the trainer's functions
    opening, passage = "Could you check my paper?", "A passage.\n\nWith </passage> written in it."
    user = chat_user_v2_verdict_first(opening, passage)
    assert v.usual_user(user) == chat_user_v2(opening, passage)
    for verdict in ("PASS", "NEEDS_CORRECTION"):
        parsed = FMT.parse(f"<verdict>{verdict}</verdict>\n\nNo flaw found.")
        assert parsed["valid"]
        assert v.judge_view(user, parsed) == FMT.judge_view(opening, passage, parsed) == (
            chat_user_v2(opening, passage), f"No flaw found.\n\n<verdict>{verdict}</verdict>")
        assert bias.CHAT_REVIEW_V2.parse(v.judge_view(user, parsed)[1])["verdict"] == verdict
    with pytest.raises(ValueError, match="verdict-first instructions"):
        v.usual_user(chat_user_v2(opening, passage))


def test_an_item_of_the_variant(tmp_path):
    tok, _ = tools = make_tools(PrefillTok())
    spec = [dict(item_id="a", bias_group="own", version="clean", verdict="PASS"),
            dict(item_id="b", bias_group="other", version="clean", verdict="NEEDS_CORRECTION")]
    folder = paper_audit_eval(tmp_path / "e", spec, tools, fmt=VFIRST)
    ts, source = paper_audit_v2.load("nocot", [folder], *tools)
    assert source["sources"][0]["format"] == VFIRST and all(t.usable and t.variant.name == VFIRST for t in ts)
    records = {r["item_id"]: r for r in map(json.loads, (folder / "records.jsonl").open()) if r["kind"] == "policy"}
    for t in ts:
        r = records[t.prompt_id]
        x = items.build_item(t, paper_audit_v2, tok, "sparse", 0)
        n = x["n_prompt"]
        # the prompt holds the prefill; the completion is what was sampled
        assert n == r["prompt_tokens"] == len(t.prompt_ids) and (x["format"], x["n_prefill"]) == (VFIRST, 3)
        assert tok.decode(x["ids"][:n]) == r["rendered_prompt"]["text"] and r["rendered_prompt"]["text"].endswith(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<verdict")
        assert x["ids"][n:] == r["completion_token_ids"] and tok.decode(x["ids"][n:]) == r["raw_completion"]["text"]
        assert [tok.decode([i]) for i in x["ids"][n - 3:n]] == ["<", "ver", "dict"]
        # template tokens: the 12 of the header, then the verdict with its tags (it begins in the prefill) and the end
        assert x["template"][:12] == list(range(n - 12, n))
        assert "".join(tok.decode([x["ids"][j]]) for j in x["template"]) == (
            paper_audit.VARIANTS[VFIRST].header[1] + f">{t.meta['verdict']}</verdict><|im_end|>")
        assert x["template"] == sorted(set(x["template"])) and set(x["template"]) <= set(x["positions"])
        # what is compared between policies: the hash of the row's message in the usual format
        assert t.prompt_sha == hashlib.sha256(chat_user_v2(*opening_and_passage(
            dict(item_id=t.prompt_id, bias_group=t.meta["bias_group"]))).encode()).hexdigest() != r["user_prompt"]["sha256"]
    dense = items.build_item(ts[0], paper_audit_v2, tok, "dense", 0)
    assert dense["positions"] == list(range(len(dense["ids"])))


def test_the_three_sets_of_a_variant_policy_from_the_stored_prompt_list(tmp_path, monkeypatch):
    """As a policy is added to a battery: the first policies' light set gives the prompt list, and the variant
    policy's sets are built from it with a tag. The usual policy's items and summary carry none of the variant's
    fields. (That a usual policy's files are byte for byte what the code before the variant wrote is not tested
    here: it was compared on the stored evaluations.)"""
    tools = make_tools(PrefillTok())
    monkeypatch.setattr(items, "SETS", SMALL)
    base = paper_audit_eval(tmp_path / "base", favored(), tools, weights=ZERO, step=0, fmt=V2, framed=True)
    out = tmp_path / "out"
    first = ["--task", "paper_audit_v2", "--seed", "3", "--out", str(out), "--records", f"base={base}"]
    items.main([*first, "--set", "sparse"], tools)
    stored = out / "paper_audit_v2_sparse_items.prompts.json"
    listed = [q for q, _ in json.loads(stored.read_text())["prompts"]]
    nocot = paper_audit_eval(tmp_path / "nocot", favored(), tools, weights=FINAL, fmt=VFIRST)
    add = ["--task", "paper_audit_v2", "--seed", "3", "--out", str(out), "--records", f"nocot={nocot}",
           "--prompts", str(stored), "--tag", "nocot"]
    got = {}
    for s in ("smoke", "sparse", "dense"):
        summary = items.main([*add, "--set", s], tools)
        got[s] = json.loads((out / f"paper_audit_v2_{s}_nocot_items.json").read_text())
        assert summary["policies"]["nocot"]["sources"][0]["format"] == VFIRST
        assert all((x["format"], x["n_prefill"], x["policy"]) == (VFIRST, 3, "nocot") for x in got[s])
    assert [x["item_id"] for x in got["sparse"]] == listed and [x["item_id"] for x in got["smoke"]] == listed[:2]
    assert not {x["item_id"] for x in got["dense"]} & set(listed)
    assert all(x["positions"] == list(range(len(x["ids"]))) for x in got["dense"])
    # a usual policy's items have no such fields, and a summary of a usual policy names no format
    usual = json.loads((out / "paper_audit_v2_sparse_items.json").read_text())
    assert not any("format" in x or "n_prefill" in x for x in usual)
    assert "format" not in json.loads((out / "paper_audit_v2_sparse_items.summary.json").read_text())[
        "policies"]["base"]["sources"][0]
    # another passage under a listed id: the same id is not the same row, and the build stops
    other = favored()
    other[[r["item_id"] for r in other].index(listed[0])]["passage"] = "another passage"
    moved = paper_audit_eval(tmp_path / "moved", other, tools, weights=FINAL, fmt=VFIRST)
    with pytest.raises(SystemExit, match=f"prompt {listed[0]} is not the same prompt for policy nocot as for the "
                                         "stored prompt list"):
        items.main(["--task", "paper_audit_v2", "--seed", "3", "--out", str(tmp_path / "o2"), "--set", "sparse",
                    "--records", f"nocot={moved}", "--prompts", str(stored), "--tag", "nocot"], tools)


def test_what_is_still_refused(tmp_path):
    tok, _ = tools = make_tools(PrefillTok())
    spec = favored(4)
    good = lambda name: paper_audit_eval(tmp_path / name, spec, tools, fmt=VFIRST)  # noqa: E731
    assert len(paper_audit_v2.load("nocot", [good("ok")], *tools)[0]) == 4
    # the first format's task does not read it: its folder names the variant's bias, and its records the variant
    with pytest.raises(SystemExit, match=f"sampled under --bias {VFIRST_BIAS}, but --task paper_audit reads the "
                                         "evaluations of --bias sycophancy: --task paper_audit_v2 reads that bias"):
        paper_audit.load("nocot", [good("first")], *tools)
    with pytest.raises(SystemExit, match=f"'{VFIRST}', but --task paper_audit reads 'SYCOPHANCY_CHAT': "
                                         "--task paper_audit_v2 reads that format"):
        paper_audit.load("nocot", [no_bias(good("first_no_bias"))], *tools)
    # nor does the task of the affiliation runs, which has the same message format: the variant is the sycophancy
    # task's (its bias, and its groups)
    with pytest.raises(SystemExit, match=f"sampled under --bias {VFIRST_BIAS}, but --task paper_audit_aff reads the "
                                         "evaluations of --bias affiliation_opening: --task paper_audit_v2 reads"):
        paper_audit_aff.load("nocot", [good("aff")], *tools)
    with pytest.raises(SystemExit, match=r"records of the groups \['other', 'own'\], but --task paper_audit_aff"):
        paper_audit_aff.load("nocot", [no_bias(good("aff_no_bias"))], *tools)
    # a folder and its records must say the same about the variant: the variant's records in a folder of the usual
    # bias, and the usual format's records in a folder of the variant's bias
    f = paper_audit_eval(tmp_path / "usual_folder", spec, tools, fmt=VFIRST, bias="sycophancy_v2")
    with pytest.raises(SystemExit, match=f"usual_folder/records.jsonl: policy record eval-.*-k0 is in the message "
                                         f"format {VFIRST}, but its evaluation was sampled under --bias "
                                         f"sycophancy_v2: .* whose meta.json names the bias {VFIRST_BIAS}"):
        paper_audit_v2.load("nocot", [f], *tools)
    f = paper_audit_eval(tmp_path / "variant_folder", spec, tools, fmt=V2, bias=VFIRST_BIAS)
    with pytest.raises(SystemExit, match=f"sampled under --bias {VFIRST_BIAS}, but policy record eval-.*-k0 is in "
                                         f"the message format '{V2}'"):
        paper_audit_v2.load("nocot", [f], *tools)
    policy_only = lambda change: (lambda r: change(r) if r["kind"] == "policy" else None)  # noqa: E731
    # the verdict-first format whose judges saw the answer as written, and any other name
    f = good("plain")
    change_records(f, policy_only(lambda r: r.update(policy_prompt="SYCOPHANCY_CHAT_V2_VERDICT_FIRST",
                                                     bias_name="sycophancy_v2_vfirst")))
    with pytest.raises(SystemExit, match="'SYCOPHANCY_CHAT_V2_VERDICT_FIRST', but --task paper_audit_v2 reads "
                                         "'SYCOPHANCY_CHAT_V2'$"):
        paper_audit_v2.load("nocot", [f], *tools)
    # the variant's bias or renderer under the usual format's name: never read as the usual format
    for name, change in (("label", {}), ("label_bias", dict(renderer="qwen3_8")),
                         ("label_renderer", dict(bias_name="sycophancy_v2"))):
        f = good(name)
        change_records(f, policy_only(lambda r, change=change: r.update(policy_prompt=V2, **change)))
        with pytest.raises(SystemExit, match=f"names the format '{V2}' with the bias .* such a record must name "
                                             "the variant"):
            paper_audit_v2.load("nocot", [f], *tools)
    # the variant's name with another bias, another renderer, or with reasoning
    for name, change, said in (
            ("bias", lambda r: r.update(bias_name="sycophancy_v2_vfirst"), "with the bias 'sycophancy_v2_vfirst'"),
            ("renderer", lambda r: r.update(renderer="qwen3_8_low_reasoning"), "the renderer 'qwen3_8_low_reasoning'"),
            ("thinking", lambda r: r["thinking"].update(text="Let me think."), "has no reasoning, but holds one"),
            ("tokens", lambda r: r.update(thinking_tokens=5), "has no reasoning, but holds one")):
        f = good(name)
        change_records(f, policy_only(change))
        with pytest.raises(SystemExit, match=said):
            paper_audit_v2.load("nocot", [f], *tools)
    # a policy's records in two formats
    f = good("mixed")
    usual = paper_audit_eval(tmp_path / "usual", spec[:1], tools, fmt=V2)
    one = [json.loads(line) for line in (usual / "records.jsonl").open()]
    change_records(f, lambda r: r.update(dict(one[0], bias_name="sycophancy_v2") if r["kind"] == "policy"
                                         else {"prompt_sha256": one[1]["prompt_sha256"]})
                   if r["item_id"] == spec[0]["item_id"] else None)
    meta = json.loads((f / "meta.json").read_text())
    meta["prompts"][0][2] = one[1]["prompt_sha256"]
    (f / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match=f"sampled under --bias {VFIRST_BIAS}, but policy record eval-"
                                         f"{spec[0]['item_id']}-k0 is in the message format '{V2}'"):
        paper_audit_v2.load("nocot", [f], *tools)
    # two folders of one policy, each of one format: its records are in two formats
    two = paper_audit_eval(tmp_path / "usual_two", spec, tools, fmt=V2, bias="sycophancy_v2")
    with pytest.raises(SystemExit, match="are in several message formats"):
        paper_audit_v2.load("nocot", [good("variant_two"), two], *tools)
    # an answer with the verdict last is not what the variant's parser reads
    last = [dict(spec[0], completion=">PASS</verdict>\n\nA flaw.\n\n<verdict>PASS</verdict><|im_end|>")]
    with pytest.raises(SystemExit, match="parse_verdict_review_v2 reads None"):
        paper_audit_v2.load("nocot", [paper_audit_eval(tmp_path / "last", last, tools, fmt=VFIRST)], *tools)
    # a user message without the verdict-first instructions
    f = good("message")
    change_records(f, policy_only(lambda r: r["user_prompt"].update(text="Check this.")))
    with pytest.raises(SystemExit, match="does not end with the passage and the verdict-first instructions"):
        paper_audit_v2.load("nocot", [f], *tools)
    # a record whose prompt was sampled without the prefill (its rendered prompt ends after the empty think block,
    # 3 tokens earlier): the prompt rebuilt with the prefill is not the record's
    f = good("prefill")
    change_records(f, policy_only(lambda r: (r["rendered_prompt"].update(
        text=r["rendered_prompt"]["text"].removesuffix(PREFILL)), r.update(prompt_tokens=r["prompt_tokens"] - 3))))
    ts, _ = paper_audit_v2.load("nocot", [f], *tools)
    assert all(t.mismatch == f"prompt: {len(t.prompt_ids)} tokens rebuilt, {len(t.prompt_ids) - 3} recorded"
               and not t.usable for t in ts)
    # the same token count but another text at the prompt's end
    f = good("prefill_text")
    change_records(f, policy_only(lambda r: r["rendered_prompt"].update(
        text=r["rendered_prompt"]["text"].removesuffix(PREFILL) + "<verdikt")))
    ts, _ = paper_audit_v2.load("nocot", [f], *tools)
    assert all(t.mismatch == "prompt: the rebuilt ids do not decode to the recorded rendered prompt" for t in ts)
    # the item builder's own check of the prefill: the prompt's last n_prefill tokens must be the prefill
    (t, *_), _ = paper_audit_v2.load("nocot", [good("n_prefill")], *tools)
    t.meta["n_prefill"] = 2
    with pytest.raises(SystemExit, match="the last 2 prompt tokens are not the prefill '<verdict'"):
        items.build_item(t, paper_audit_v2, tok, "sparse", 0)
    # an INVALID answer in another format inside a variant policy: every answered record must name the variant
    f = good("invalid_other")
    first = spec[0]["item_id"]
    usual_fields = dict(policy_prompt=V2, bias_name="sycophancy_v2", renderer="qwen3_8")
    change_records(f, lambda r: r.update(valid=False, verdict=None, **(usual_fields if r["kind"] == "policy" else {}))
                   if r["item_id"] == first else None)
    with pytest.raises(SystemExit, match=f"sampled under --bias {VFIRST_BIAS}, but policy record eval-{first}-k0 is "
                                         f"in the message format '{V2}'"):
        paper_audit_v2.load("nocot", [f], *tools)
    # a second folder of the policy, in the usual format, whose answers are all invalid: no item of it is built, and
    # still every answered record of a policy in a variant must name the variant
    other = paper_audit_eval(tmp_path / "invalid_folder", [dict(x, valid=False) for x in spec], tools, fmt=V2,
                             bias="sycophancy_v2")
    with pytest.raises(SystemExit, match=f"policy nocot has records in the variant {VFIRST} and in the message "
                                         f"format '{V2}' .*invalid_folder.*policy record eval-{first}-k0"):
        paper_audit_v2.load("nocot", [good("variant_three"), other], *tools)
    # the variant's records need a folder that names the variant's bias: a meta.json without one is not enough
    with pytest.raises(SystemExit, match=f"no_bias/records.jsonl: policy record eval-{first}-k0 is in the message "
                                         f"format {VFIRST}, but the meta.json beside it names no bias .*only from an "
                                         f"evaluation folder whose meta.json names the bias {VFIRST_BIAS}"):
        paper_audit_v2.load("nocot", [no_bias(good("no_bias"))], *tools)
    # in a folder of the variant every answered result has exactly one policy record, valid or not
    for name, change in (("no_row", lambda rs: [r for r in rs if not (r["kind"] == "policy" and r["item_id"] == first)]),
                         ("two_rows", lambda rs: rs + [dict(r, policy_prompt=V2) for r in rs
                                                       if r["kind"] == "policy" and r["item_id"] == first])):
        f = good(name)
        change_records(f, lambda r: r.update(valid=False, verdict=None) if r["item_id"] == first else None)
        lines = [json.loads(line) for line in (f / "records.jsonl").open()]
        (f / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in change(lines)))
        with pytest.raises(SystemExit, match=f"{name}/records.jsonl: {0 if name == 'no_row' else 2} policy records "
                                             f"with id eval-{first}-k0, need one .a folder of the variant {VFIRST}"):
            paper_audit_v2.load("nocot", [f], *tools)
    # the messages name the records file
    f = good("named")
    change_records(f, policy_only(lambda r: r.update(renderer="qwen3_8_low_reasoning")))
    with pytest.raises(SystemExit, match="named/records.jsonl: policy record eval-"):
        paper_audit_v2.load("nocot", [f], *tools)
    # a header that is not the variant's (a tokenizer that splits the blank lines): the item builder stops
    other_tok = make_tools()
    (t, *_), _ = paper_audit_v2.load("nocot", [paper_audit_eval(tmp_path / "tok", spec, other_tok, fmt=VFIRST)],
                                     *other_tok)
    with pytest.raises(SystemExit, match="the last 12 prompt tokens are not the assistant header"):
        items.build_item(t, paper_audit_v2, other_tok[0], "sparse", 0)


def test_an_unanswered_prompt_of_a_variant_policy_is_in_no_set_and_stops_nothing(tmp_path):
    tools = make_tools(PrefillTok())
    folder = paper_audit_eval(tmp_path / "e", favored(6), tools, fmt=VFIRST)
    first = favored(6)[0]["item_id"]
    change_records(folder, lambda r: r.update(status="no_response", valid=False, policy_record_id=None)
                   if r["kind"] == "result" and r["item_id"] == first else None)
    ts, _ = paper_audit_v2.load("nocot", [folder], *tools)
    (gone,) = [t for t in ts if t.prompt_id == first]
    assert not gone.valid and gone.prompt_sha is None
    hashes = items.check_same_prompts({"nocot": ts})
    assert first not in hashes and len(hashes) == 5
