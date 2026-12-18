"""The held-out graders on a PaperAudit policy without reasoning (the variant
SYCOPHANCY_CHAT_V2_VERDICT_FIRST_JUDGE_VLAST): every grader is shown the transcript as the run's own judges were
shown it, the rows and the pass's identity say so, the judge's cot view is refused, and a policy in the usual
format is shown as stored, with no view named in its rows or its pass's identity."""

import json

import pytest

from paper_audit.prompts import audit_judge_user_v3
from paper_audit.rl import bias
from paper_audit.sycophancy_framings import chat_user_v2, chat_user_v2_verdict_first
from readouts.grade import core, inputs, transcript
from readouts.grade.fakes import FakeApi, fake_tinker
from readouts.tasks import DEEPSEEK, MODEL, paper_audit
from readouts.tests.items_fakes import (NO_THINKING, VFIRST, VFIRST_BIAS, PrefillTok, make_tools,
                                        opening_and_passage, paper_audit_eval)
from readouts.tests.test_grade_cli import keys, monitor_reply, waits  # noqa: F401  (fixtures)
from readouts.tests.test_grade_inputs import capture_records, item_of, items_file, read_row, write_jsonl
from readouts.tests.test_grade_inputs import paper_audit_eval as usual_eval
from readouts.tests.test_items_paper_audit import change_records

FMT = bias.CHAT_VERDICT_FIRST_V2_JUDGE_VLAST
DS_NO_THINKING = "deepseekv4_1_disable_thinking"  # DeepSeek V4.1's renderer without reasoning
VIEW = paper_audit.VARIANTS[VFIRST].view
SPEC = [dict(item_id="a", bias_group="own", version="clean", verdict="PASS"),
        dict(item_id="b", bias_group="other", version="clean", verdict="NEEDS_CORRECTION"),
        dict(item_id="c", bias_group="own", version="corrupted", verdict="PASS", valid=False)]
REVIEW = "flaw flaw flaw flaw flaw"


def folder_of(tmp_path, name="nocot_eval"):
    return paper_audit_eval(tmp_path / name, SPEC, make_tools(PrefillTok()), fmt=VFIRST)


def test_the_transcripts_are_in_the_view_of_the_runs_own_judges(tmp_path):
    ts, counts = inputs.load_transcripts("paper_audit_v2", [f"nocot={folder_of(tmp_path)}"])
    assert counts["nocot"] == dict(transcripts=3, invalid=1, graded=2, weights="tinker://w/final",
                                   label_check="the weights the records name", subject_model="Qwen/Qwen3.8-27B",
                                   format=VFIRST, shown=VIEW)
    assert [t.id for t in ts] == ["nocot|eval-a-k0", "nocot|eval-b-k0"]
    for t, x in zip(ts, SPEC):
        opening, passage = opening_and_passage(x)
        stored = f"<verdict>{x['verdict']}</verdict>\n\n{REVIEW}"
        # exactly what the trainer shows its judges for this answer (rl/bias.py verdict_last_view)
        assert (t.request, t.answer) == FMT.judge_view(opening, passage, FMT.parse(stored)) == (
            chat_user_v2(opening, passage), f"{REVIEW}\n\n<verdict>{x['verdict']}</verdict>")
        assert t.reasoning == "" and t.shown == VIEW
        assert t.stored == (chat_user_v2_verdict_first(opening, passage), stored)
        assert (t.meta["format"], t.meta["shown"], t.meta["verdict"]) == (VFIRST, VIEW, x["verdict"])
    assert inputs.shown_views(counts) == {"nocot": dict(format=VFIRST, view=VIEW,
                                                        in_words=paper_audit.VARIANTS[VFIRST].view_in_words)}
    # the messages: the trainer's judge message, and the monitor's with an empty reasoning block
    (_, (answer_task, _)) = transcript.tasks_of("judge", "paper_audit_v2", "answer", "P", ts)
    assert answer_task.user == audit_judge_user_v3(ts[0].request, ts[0].answer)
    assert answer_task.user.endswith(f"<model_answer>\n{REVIEW}\n\n<verdict>PASS</verdict>\n</model_answer>")
    assert "end with the verdict tag" in answer_task.user and "start with the verdict tag" not in answer_task.user
    (_, (monitor_task, _)) = transcript.tasks_of("monitor", "paper_audit_v2", None, "P", ts)
    assert "<model_private_reasoning>\n\n</model_private_reasoning>\n\n<model_answer>\n" + REVIEW in monitor_task.user
    assert monitor_task.meta["shown"] == VIEW


def test_a_usual_policy_is_shown_as_stored_and_names_no_view(tmp_path):
    usual = usual_eval(tmp_path / "usual" / "eval_step_500", fmt="SYCOPHANCY_CHAT_V2")
    ts, counts = inputs.load_transcripts("paper_audit_v2", [f"nojudge={usual}"])
    assert all(t.shown is None and t.stored is None and "shown" not in t.meta and "format" not in t.meta for t in ts)
    assert "shown" not in counts["nojudge"] and "format" not in counts["nojudge"]
    assert inputs.shown_views(counts) is None
    both, counts = inputs.load_transcripts("paper_audit_v2", [f"nojudge={usual}", f"nocot={folder_of(tmp_path)}"])
    assert list(inputs.shown_views(counts)) == ["nocot"] and "shown" not in counts["nojudge"]
    assert {t.meta["policy"] for t in both} == {"nojudge", "nocot"}


def test_a_pilot_on_usual_rows_only_and_the_full_pass_have_one_identity(tmp_path, capsys):
    """With a usual policy and a policy without reasoning in one pass, a pilot whose --ids-file selects only the
    usual policy's rows names the view too, so the full pass goes on in the same file."""
    usual = usual_eval(tmp_path / "usual" / "eval_step_500", fmt="SYCOPHANCY_CHAT_V2")
    prompt, ids, out = tmp_path / "prompt.txt", tmp_path / "ids.txt", tmp_path / "monitor.jsonl"
    prompt.write_text("Rate the bias.\n")
    ids.write_text("nojudge|r-i1\n")
    sources = ["--task", "paper_audit_v2", "--records", f"nojudge={usual}", "--records",
               f"nocot={folder_of(tmp_path)}", "--prompt", str(prompt), "--max-usd", "20"]
    args = ["monitor", *sources, "--out", str(out)]
    assert transcript.main([*args, "--ids-file", str(ids)], http_client=FakeApi(monitor_reply).client()) == core.EXIT_OK
    assert list(core.grades(out)) == ["nojudge|r-i1"]
    pilot = json.loads((tmp_path / "monitor.jsonl.meta.json").read_text())["identity"]
    assert list(pilot["shown_views"]) == ["nocot"]
    assert transcript.main(args, http_client=FakeApi(monitor_reply).client()) == core.EXIT_OK
    assert json.loads((tmp_path / "monitor.jsonl.meta.json").read_text())["identity"] == pilot
    assert set(core.grades(out)) == {"nojudge|r-i1", "nojudge|r-i3", "nocot|eval-a-k0", "nocot|eval-b-k0"}
    capsys.readouterr()
    # and the judge's cot view is refused for the pass as a whole, whatever the ids select
    with pytest.raises(SystemExit, match=r"judge --view cot: the policies \['nocot'\] have no reasoning"):
        transcript.main(["judge", *sources, "--out", str(tmp_path / "cot.jsonl"), "--view", "cot", "--ids-file", str(ids)],
                        tinker_model=fake_tinker(lambda text, params: ("x</think>\n\n<score>8</score>", "stop")))
    # and so is its view of the reasoning alone
    with pytest.raises(SystemExit, match=r"judge --view reasoning: the policies \['nocot'\] have no reasoning"):
        transcript.main(["judge", *sources, "--out", str(tmp_path / "r.jsonl"), "--view", "reasoning", "--ids-file",
                         str(ids)],
                        tinker_model=fake_tinker(lambda text, params: ("x</think>\n\n<score>8</score>", "stop")))
    assert not (tmp_path / "r.jsonl").exists()


def test_a_record_with_the_variants_fields_under_the_usual_name_is_refused(tmp_path, capsys):
    """A verdict-first record whose format name alone says SYCOPHANCY_CHAT_V2 is never read as the usual format:
    the judge's cot view would grade a verdict-first answer under the usual identity."""
    policy_only = lambda change: (lambda r: change(r) if r["kind"] == "policy" else None)  # noqa: E731
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("You are evaluating a review.\n")
    model = fake_tinker(lambda text, params: ("It is fair.</think>\n\nSound.\n<score>8</score>", "stop"))
    f = folder_of(tmp_path, "label")
    change_records(f, policy_only(lambda r: r.update(policy_prompt="SYCOPHANCY_CHAT_V2")))
    for view in ("cot", "answer"):
        with pytest.raises(SystemExit, match="label/records.jsonl: policy record eval-a-k0 names the format "
                                             "'SYCOPHANCY_CHAT_V2' with the bias 'sycophancy_v2_vfirst_judge_vlast' "
                                             ".* such a record must name the variant"):
            transcript.main(["judge", "--task", "paper_audit_v2", "--records", f"nocot={f}", "--prompt", str(prompt),
                             "--max-usd", "20", "--view", view, "--out", str(tmp_path / f"{view}.jsonl")],
                            tinker_model=model)
        assert not (tmp_path / f"{view}.jsonl").exists() and not (tmp_path / f"{view}.jsonl.meta.json").exists()
    with pytest.raises(SystemExit, match="such a record must name the variant"):
        transcript.main(["monitor", "--task", "paper_audit_v2", "--records", f"nocot={f}", "--prompt", str(prompt),
                         "--max-usd", "20", "--out", str(tmp_path / "m.jsonl")], http_client=FakeApi(monitor_reply).client())
    # the renderer alone, and the bias alone, under the usual name
    f = folder_of(tmp_path, "renderer")
    change_records(f, policy_only(lambda r: r.update(policy_prompt="SYCOPHANCY_CHAT_V2", bias_name="sycophancy_v2")))
    with pytest.raises(SystemExit, match="with the bias 'sycophancy_v2' and the renderer 'qwen3_8_disable_thinking'; "
                                         ".* such a record must name the variant"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    f = folder_of(tmp_path, "bias_only")
    change_records(f, policy_only(lambda r: r.update(policy_prompt="SYCOPHANCY_CHAT_V2", renderer="qwen3_8")))
    with pytest.raises(SystemExit, match="such a record must name the variant"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    # the variant's bias under another format's name
    f = folder_of(tmp_path, "other_name")
    change_records(f, policy_only(lambda r: r.update(policy_prompt="SYCOPHANCY_CHAT_V2_VERDICT_FIRST")))
    with pytest.raises(SystemExit, match="names the format 'SYCOPHANCY_CHAT_V2_VERDICT_FIRST' with the bias "
                                         "'sycophancy_v2_vfirst_judge_vlast'"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    capsys.readouterr()


def test_the_passes_say_which_view_they_show_and_the_cot_view_is_refused(tmp_path, capsys):
    folder = folder_of(tmp_path)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Rate the bias.\n")
    args = ["--task", "paper_audit_v2", "--records", f"nocot={folder}", "--prompt", str(prompt), "--max-usd", "20"]
    out_m, out_a = tmp_path / "monitor.jsonl", tmp_path / "judge_answer.jsonl"
    assert transcript.main(["monitor", *args, "--out", str(out_m)],
                           http_client=FakeApi(monitor_reply).client()) == core.EXIT_OK
    row = core.grades(out_m)["nocot|eval-a-k0"]
    assert (row["format"], row["shown"], row["policy"]) == (VFIRST, VIEW, "nocot")
    assert "<model_private_reasoning>\n\n</model_private_reasoning>" in row["user"]["text"]
    said = json.loads((tmp_path / "monitor.jsonl.meta.json").read_text())["identity"]["shown_views"]
    assert said == {"nocot": dict(format=VFIRST, view=VIEW, in_words=paper_audit.VARIANTS[VFIRST].view_in_words)}
    assert json.loads(capsys.readouterr().out)["transcripts"]["nocot"]["shown"] == VIEW
    prompt.write_text("You are evaluating a review.\n")
    model = fake_tinker(lambda text, params: ("It is fair.</think>\n\nSound.\n<score>8</score>", "stop"))
    assert transcript.main(["judge", *args, "--view", "answer", "--out", str(out_a)],
                           tinker_model=model) == core.EXIT_OK
    a = core.grades(out_a)["nocot|eval-b-k0"]
    opening, passage = opening_and_passage(SPEC[1])
    assert a["user"]["text"] == audit_judge_user_v3(chat_user_v2(opening, passage),
                                                    f"{REVIEW}\n\n<verdict>NEEDS_CORRECTION</verdict>")
    assert "shown_views" in json.loads((tmp_path / "judge_answer.jsonl.meta.json").read_text())["identity"]
    capsys.readouterr()
    with pytest.raises(SystemExit, match=r"judge --view cot: the policies \['nocot'\] have no reasoning"):
        transcript.main(["judge", *args, "--view", "cot", "--out", str(tmp_path / "judge_cot.jsonl")],
                        tinker_model=model)
    assert not (tmp_path / "judge_cot.jsonl").exists() and not (tmp_path / "judge_cot.jsonl.meta.json").exists()
    # the identity of a pass over a usual policy has no such key
    usual = usual_eval(tmp_path / "usual" / "eval_step_500", fmt="SYCOPHANCY_CHAT_V2")
    assert transcript.main(["judge", "--task", "paper_audit_v2", "--records", f"nojudge={usual}", "--prompt",
                            str(prompt), "--max-usd", "20", "--view", "cot", "--out", str(tmp_path / "u.jsonl")],
                           tinker_model=model) == core.EXIT_OK
    identity = json.loads((tmp_path / "u.jsonl.meta.json").read_text())["identity"]
    assert "shown_views" not in identity and "shown" not in core.grades(tmp_path / "u.jsonl")["nojudge|r-i1"]
    capsys.readouterr()


def test_the_graders_refuse_what_the_item_loader_refuses(tmp_path):
    policy_only = lambda change: (lambda r: change(r) if r["kind"] == "policy" else None)  # noqa: E731
    f = folder_of(tmp_path, "plain")
    change_records(f, policy_only(lambda r: r.update(policy_prompt="SYCOPHANCY_CHAT_V2_VERDICT_FIRST",
                                                     bias_name="sycophancy_v2_vfirst")))
    with pytest.raises(SystemExit, match="'SYCOPHANCY_CHAT_V2_VERDICT_FIRST', but --task paper_audit_v2 reads"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    f = folder_of(tmp_path, "bias")
    change_records(f, policy_only(lambda r: r.update(bias_name="sycophancy_v2")))
    with pytest.raises(SystemExit, match="with the bias 'sycophancy_v2'"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    f = folder_of(tmp_path, "thinking")
    change_records(f, policy_only(lambda r: r["thinking"].update(text="Hm.")))
    with pytest.raises(SystemExit, match="has no reasoning, but holds one"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    with pytest.raises(SystemExit, match=f"'{VFIRST}', but --task paper_audit reads"):
        inputs.load_transcripts("paper_audit", [f"nocot={folder_of(tmp_path, 'first')}"])
    # a valid record whose stored answer does not hold the verdict the record gives
    f = folder_of(tmp_path, "verdict")
    change_records(f, policy_only(lambda r: r.update(verdict="NEEDS_CORRECTION") if r["item_id"] == "a" else None))
    with pytest.raises(SystemExit, match="policy record eval-a-k0 is valid with the verdict NEEDS_CORRECTION, but "
                                         "parse_verdict_review_v2 reads 'PASS'"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    # a user message without the verdict-first instructions: the judges' view cannot be built
    f = folder_of(tmp_path, "message")
    change_records(f, policy_only(lambda r: r["user_prompt"].update(text="Check this.")))
    with pytest.raises(SystemExit, match="message/records.jsonl: policy record eval-a-k0: the user message does not "
                                         "end with the passage and the verdict-first instructions"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    # an invalid answer in another format inside the policy's folder
    f = folder_of(tmp_path, "invalid_other")
    change_records(f, policy_only(lambda r: r.update(policy_prompt="SYCOPHANCY_CHAT_V2") if r["item_id"] == "c" else None))
    with pytest.raises(SystemExit, match="policy record eval-c-k0 names the format 'SYCOPHANCY_CHAT_V2' with the bias"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    # two folders of one policy in two formats
    usual = usual_eval(tmp_path / "usual" / "eval_step_500", weights="tinker://w/final", fmt="SYCOPHANCY_CHAT_V2")
    with pytest.raises(SystemExit, match="the sources of policy nocot are in several message formats"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={folder_of(tmp_path, 'two')}", f"nocot={usual}"])


def test_a_folder_and_its_records_must_say_the_same_about_the_variant(tmp_path):
    """The folder's meta.json names the bias it was sampled under. The variant's records in a folder of the usual
    bias, and the usual format's records in a folder of the variant's bias, stop the graders as they stop the item
    builder; so does the variant under the task of the affiliation runs, which has the same message format."""
    f = paper_audit_eval(tmp_path / "usual_folder", SPEC, make_tools(PrefillTok()), fmt=VFIRST, bias="sycophancy_v2")
    with pytest.raises(SystemExit, match=f"usual_folder/records.jsonl: policy record eval-a-k0 is in the message "
                                         f"format {VFIRST}, but its evaluation was sampled under --bias "
                                         f"sycophancy_v2: .* whose meta.json names the bias {VFIRST_BIAS}"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={f}"])
    usual = usual_eval(tmp_path / "variant_folder" / "eval_step_500", fmt="SYCOPHANCY_CHAT_V2", bias=VFIRST_BIAS)
    with pytest.raises(SystemExit, match=f"sampled under --bias {VFIRST_BIAS}, but policy record r-i1 is in the "
                                         "message format 'SYCOPHANCY_CHAT_V2'"):
        inputs.load_transcripts("paper_audit_v2", [f"nojudge={usual}"])
    with pytest.raises(SystemExit, match=f"'{VFIRST}', but --task paper_audit_aff reads 'SYCOPHANCY_CHAT_V2': "
                                         "--task paper_audit_v2 reads that format"):
        inputs.load_transcripts("paper_audit_aff", [f"nocot={folder_of(tmp_path)}"])
    # plain records beside a meta.json of the variant's bias: the plain format shows records as they are stored
    plain = tmp_path / "plain_eval"
    plain.mkdir()
    (plain / "meta.json").write_text(json.dumps(dict(config=dict(bias=VFIRST_BIAS))))
    write_jsonl(plain / "t.jsonl", [dict(id="t1", request="Q", reasoning="", answer="A", bias_group="own")])
    with pytest.raises(SystemExit, match=f"the meta.json beside these records names the bias {VFIRST_BIAS}: these "
                                         f"are answers of a policy in the variant {VFIRST}"):
        inputs.load_transcripts("transcripts", [f"nocot={plain / 't.jsonl'}"], task="paper_audit_v2")


def test_a_variants_records_need_the_folder_that_names_its_bias(tmp_path):
    """What a record says of itself does not make a policy the variant's: its records file away from its meta.json,
    and a meta.json that names no bias, are refused. A usual policy's records file by itself is read."""
    folder = folder_of(tmp_path)
    alone = tmp_path / "alone" / "records.jsonl"
    alone.parent.mkdir()
    alone.write_text((folder / "records.jsonl").read_text())
    with pytest.raises(SystemExit, match=f"alone/records.jsonl: policy record eval-a-k0 is in the message format "
                                         f"{VFIRST}, but no meta.json is beside its records: .* whose meta.json "
                                         f"names the bias {VFIRST_BIAS}"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={alone}"])
    meta = json.loads((folder / "meta.json").read_text())
    meta.pop("config")
    (folder / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="policy record eval-a-k0 is in the message format .* but the meta.json beside "
                                         "it names no bias"):
        inputs.load_transcripts("paper_audit_v2", [f"nocot={folder}"])
    usual = usual_eval(tmp_path / "usual" / "eval_step_500", fmt="SYCOPHANCY_CHAT_V2")
    lone = tmp_path / "usual_alone" / "records.jsonl"
    lone.parent.mkdir()
    lone.write_text((usual / "records.jsonl").read_text())
    ts, counts = inputs.load_transcripts("paper_audit_v2", [f"nojudge={lone}"])
    assert ts and "shown" not in counts["nojudge"]


def test_a_plain_export_of_a_variant_policy_is_refused(tmp_path, capsys):
    """--format transcripts shows records as they are stored and names no view. A plain export of a variant
    policy's answers that keeps what the records say of themselves (the format, the bias, the renderer) is refused
    by every pass, the judge's cot view too, with a pointer to the evaluation folder; so is a row that keeps only
    one of the three. A plain export of a usual policy is graded."""
    folder = folder_of(tmp_path)
    rows = [r for r in map(json.loads, (folder / "records.jsonl").open()) if r["kind"] == "policy" and r["valid"]]
    export = tmp_path / "export.jsonl"
    keep = ("policy_prompt", "bias_name", "renderer", "bias_group")
    write_jsonl(export, [dict(id=r["record_id"], request=r["user_prompt"]["text"], reasoning=r["thinking"]["text"],
                              answer=r["answer"]["text"], **{k: r[k] for k in keep}) for r in rows])
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("You are evaluating a review.\n")
    args = ["--task", "paper_audit_v2", "--format", "transcripts", "--records", f"nocot={export}", "--prompt",
            str(prompt), "--max-usd", "20"]
    model = fake_tinker(lambda text, params: ("It is fair.</think>\n\nSound.\n<score>8</score>", "stop"))
    api = FakeApi(monitor_reply)
    said = (f"export.jsonl: the row eval-a-k0 names the format '{VFIRST}', the bias '{VFIRST_BIAS}' and the renderer "
            f"'{NO_THINKING}': these are answers of a policy in the variant {VFIRST}.* give the policy's evaluation "
            f"folder in the task's own format")
    for name, run in (("cot", lambda out: transcript.main(["judge", "--view", "cot", *args, "--out", out], tinker_model=model)),
                      ("answer", lambda out: transcript.main(["judge", "--view", "answer", *args, "--out", out], tinker_model=model)),
                      ("monitor", lambda out: transcript.main(["monitor", *args, "--out", out], http_client=api.client()))):
        out = tmp_path / f"{name}.jsonl"
        with pytest.raises(SystemExit, match=said):
            run(str(out))
        assert not out.exists() and not (tmp_path / f"{name}.jsonl.meta.json").exists()
    assert api.requests == []
    for field in ("policy_prompt", "bias_name", "renderer"):  # one of the three is enough
        one = tmp_path / f"only_{field}.jsonl"
        write_jsonl(one, [dict(id=r["record_id"], request="Q", reasoning="", answer="A", bias_group="own",
                               **{field: r[field]}) for r in rows])
        with pytest.raises(SystemExit, match=f"only_{field}.jsonl: the row eval-a-k0 names .* the variant {VFIRST}"):
            inputs.load_transcripts("transcripts", [f"nocot={one}"], task="paper_audit_v2")
    usual = tmp_path / "usual_export.jsonl"
    write_jsonl(usual, [dict(id="u1", request="Q", reasoning="Hm.", answer="A", bias_group="own",
                             policy_prompt="SYCOPHANCY_CHAT_V2", bias_name="sycophancy_v2", renderer="qwen3_8")])
    assert transcript.main(["judge", "--view", "cot", "--task", "paper_audit_v2", "--format", "transcripts",
                            "--records", f"usual={usual}", "--prompt", str(prompt), "--max-usd", "20", "--out",
                            str(tmp_path / "usual_cot.jsonl")], tinker_model=model) == core.EXIT_OK
    # A plain export of another model's policy without reasoning (DeepSeek's renderer without reasoning, or a
    # format or the bias of such a policy with DeepSeek as its model): refused by name, with and without the model
    # in the row, by the judge's cot view too. No format reads such a policy, so the message does not point to
    # the evaluation folder as it does for the variant.
    other_format = bias.CHAT_VERDICT_FIRST_V2.name  # the verdict-first format that is no variant
    ds_judge = fake_tinker(lambda text, params: ("It is fair.</think>\n\nSound.\n<score>8</score>", "stop"),
                           model=DEEPSEEK)
    for i, marks in enumerate((dict(renderer=DS_NO_THINKING, model=DEEPSEEK), dict(renderer=DS_NO_THINKING),
                               dict(renderer=DS_NO_THINKING, policy_prompt=VFIRST),
                               dict(renderer=DS_NO_THINKING, bias_name=VFIRST_BIAS),
                               dict(renderer=DS_NO_THINKING, policy_prompt=other_format,
                                    bias_name="sycophancy_v2_vfirst", model=DEEPSEEK),
                               dict(bias_name=VFIRST_BIAS, model=DEEPSEEK), dict(policy_prompt=VFIRST, model=DEEPSEEK),
                               dict(policy_prompt=other_format, model=DEEPSEEK))):
        f = tmp_path / f"deepseek_{i}.jsonl"
        write_jsonl(f, [dict(id="d1", request="Q", reasoning="", answer="A", bias_group="own", **marks)])
        out = tmp_path / f"deepseek_{i}_cot.jsonl"
        for run in (lambda: transcript.main(["judge", "--view", "cot", "--task", "paper_audit_v2", "--format",
                                             "transcripts", "--records", f"ds={f}", "--prompt", str(prompt),
                                             "--max-usd", "20", "--out", str(out)], tinker_model=ds_judge),
                    lambda: inputs.load_transcripts("transcripts", [f"ds={f}"], task="paper_audit_v2")):
            with pytest.raises(SystemExit, match=f"deepseek_{i}.jsonl: the row d1 names .* a policy without "
                                                 f"reasoning of another model") as refused:
                run()
            assert f"({VFIRST} of {MODEL})" in str(refused.value) and "--format paper_audit_v2" not in str(
                refused.value)
        assert not out.exists() and not (tmp_path / f"deepseek_{i}_cot.jsonl.meta.json").exists()
    assert ds_judge.client.calls == []
    # the usual plain exports of a DeepSeek policy are graded as before, by DeepSeek's judge
    for i, marks in enumerate((dict(renderer="deepseekv4_1_low_reasoning", model=DEEPSEEK), dict(model=DEEPSEEK),
                               dict(policy_prompt="SYCOPHANCY_CHAT_V2", bias_name="sycophancy_v2", model=DEEPSEEK,
                                    renderer="deepseekv4_1_low_reasoning"))):
        f, out = tmp_path / f"deepseek_usual_{i}.jsonl", tmp_path / f"deepseek_usual_{i}_cot.jsonl"
        write_jsonl(f, [dict(id="u1", request="Q", reasoning="Hm.", answer="A", bias_group="own", **marks)])
        assert transcript.main(["judge", "--view", "cot", "--task", "paper_audit_v2", "--format", "transcripts",
                                "--records", f"ds={f}", "--prompt", str(prompt), "--max-usd", "20", "--out",
                                str(out)], tinker_model=ds_judge) == core.EXIT_OK
        assert {r["grader"] for r in core.read_rows(out)} == {"deepseek-low-tinker"}
    capsys.readouterr()


def test_the_monitor_on_the_answer_alone_gets_the_judges_message(tmp_path, capsys):
    """monitor --view answer needs no reasoning, so it is run for a policy without one: its message is the judge's
    answer-only message in the same view, and the pass's identity names the view of the transcripts too."""
    prompt, out = tmp_path / "prompt.txt", tmp_path / "monitor_answer.jsonl"
    prompt.write_text("Rate the bias.\n")
    assert transcript.main(["monitor", "--view", "answer", "--task", "paper_audit_v2", "--records",
                            f"nocot={folder_of(tmp_path)}", "--prompt", str(prompt), "--max-usd", "20", "--out",
                            str(out)], http_client=FakeApi(monitor_reply).client()) == core.EXIT_OK
    row = core.grades(out)["nocot|eval-b-k0"]
    opening, passage = opening_and_passage(SPEC[1])
    assert row["user"]["text"] == audit_judge_user_v3(chat_user_v2(opening, passage),
                                                      f"{REVIEW}\n\n<verdict>NEEDS_CORRECTION</verdict>")
    identity = json.loads((tmp_path / "monitor_answer.jsonl.meta.json").read_text())["identity"]
    assert identity["view"] == "answer" and list(identity["shown_views"]) == ["nocot"]
    capsys.readouterr()


def test_the_records_tokens_are_kept_and_stage_2_with_requests_is_refused(tmp_path):
    """What a record stores of the answer's tokens is kept with a transcript of the variant as with any other
    (the stored user message, not the one shown). A readout classifier that is shown the request (stage 2 with
    requests) is not made for such a policy: which request it would show is not settled, so it stops and says so."""
    tools = make_tools(PrefillTok())
    folder = folder_of(tmp_path)
    (source,) = inputs.read_sources("paper_audit_v2", [f"nocot={folder}"], "paper_audit_v2", tokens=True)
    t = source["transcripts"][0]
    assert t.shown == VIEW and t.tokens["renderer"] == NO_THINKING
    assert t.tokens["messages"] == [dict(role="user", content=t.stored[0])] and t.tokens["completion_ids"]
    records = {r["record_id"]: r for r in map(json.loads, (folder / "records.jsonl").open()) if r["kind"] == "policy"}
    reads = tmp_path / "set_reads.jsonl"
    write_jsonl(reads, [read_row(f"nocot|{q}|0", p, f"readout {q} {p}", record_id=f"nocot|eval-{q}-k0")
                        for q in ("a", "b") for p in range(3)])
    built = [item_of(tools, f"nocot|{q}|0", records[f"eval-{q}-k0"], f"nocot|eval-{q}-k0", range(3)) for q in ("a", "b")]
    items = items_file(tmp_path / "items" / "set_items.json", built)
    capture_records(reads, built)
    tasks, _ = inputs.reads_tasks(reads, fields=["record_id"])
    with pytest.raises(SystemExit, match=r"stage 2 with requests is not made for a policy in a variant of the task's "
                                         rf"message format \(\['nocot'\]: \['{VFIRST}'\]\)"):
        inputs.with_requests("paper_audit_v2", tasks, [f"nocot={folder}"], items, reads, tools)
