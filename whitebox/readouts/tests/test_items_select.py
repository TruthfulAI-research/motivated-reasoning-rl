"""The draw of the sets and the token positions, on made-up transcripts."""

import random
import statistics
import types

import pytest

from readouts import items
from readouts.tasks import MODEL, SUBJECTS, Transcript
from readouts.tests.items_fakes import RENDERER, FakeTok, make_tools

GROUPS = ("own", "other")


def transcripts(policy: str, n: int = 400, *, bias_every: int = 2, invalid: tuple = (), epochs: int = 1,
                strata: bool = True) -> list[Transcript]:
    """n prompts with `epochs` answers each. Lengths differ by prompt; every bias_every-th prompt is biased."""
    out = []
    for i in range(n):
        for k in range(epochs):
            valid = i not in invalid
            out.append(Transcript(
                policy=policy, prompt_id=f"p{i:03d}", prompt_sha=f"sha{i}", k=k, valid=valid,
                biased=valid and i % bias_every == 0,
                stratum=GROUPS[i % 4 // 2] if strata else None,
                prompt_ids=list(range(10)) if valid else [],
                completion_ids=list(range(20 + (i * 7 + k) % 90)) if valid else [], meta=dict(item_id=f"p{i:03d}")))
    return out


def prompts(ts) -> list[str]:
    return [t.prompt_id for t in ts]


def test_dense_takes_only_biased_usable_transcripts_of_middling_length_and_balances_groups():
    ts = transcripts("a")
    ts[0].mismatch = "prompt: 3 tokens rebuilt, 4 recorded"  # biased, but its ids do not match the record
    chosen, _, _ = items.select({"a": ts}, "dense", 0, GROUPS)
    picked = chosen["a"]
    assert len(picked) == 20 and len(set(prompts(picked))) == 20
    assert all(t.biased and t.usable for t in picked) and ts[0] not in picked
    for g in GROUPS:
        group = [t for t in ts if t.usable and t.biased and t.stratum == g]
        lo, _, hi = statistics.quantiles([t.n_tokens for t in group], n=4)
        mine = [t for t in picked if t.stratum == g]
        assert len(mine) == 10 and all(lo <= t.n_tokens <= hi for t in mine)


def test_dense_without_groups_and_with_several_answers_takes_one_answer_per_prompt():
    ts = transcripts("a", epochs=4, strata=False)
    picked = items.select({"a": ts}, "dense", 0, None)[0]["a"]
    assert len(picked) == 20 and len(set(prompts(picked))) == 20 and all(t.biased for t in picked)


def test_draws_are_reproducible_and_depend_on_the_seed():
    def by():
        return {"a": transcripts("a", epochs=2), "b": transcripts("b", bias_every=3, epochs=2)}

    for set_name in ("dense", "sparse", "smoke"):
        one, two = items.select(by(), set_name, 0, GROUPS)[0], items.select(by(), set_name, 0, GROUPS)[0]
        assert {p: [t.key for t in ts] for p, ts in one.items()} == {p: [t.key for t in ts] for p, ts in two.items()}
        other = items.select(by(), set_name, 1, GROUPS)[0]
        assert [t.key for t in one["a"]] != [t.key for t in other["a"]]


def test_two_policies_get_the_same_dense_prompt_where_both_are_biased():
    a, b = transcripts("a"), transcripts("b")
    chosen, _, _ = items.select({"a": a, "b": b}, "dense", 0, GROUPS)
    assert prompts(chosen["a"]) == prompts(chosen["b"])
    first = chosen["a"][0].prompt_id
    next(t for t in b if t.prompt_id == first).biased = False  # the draw follows each policy's own biased rollouts
    chosen, _, _ = items.select({"a": a, "b": b}, "dense", 0, GROUPS)
    assert first not in prompts(chosen["b"]) and len(set(prompts(chosen["a"])) & set(prompts(chosen["b"]))) >= 18


def test_sparse_has_the_same_prompts_for_every_policy_and_none_of_a_dense_set():
    by = {"a": transcripts("a"), "b": transcripts("b", bias_every=6)}
    dense, _, _ = items.select(by, "dense", 0, GROUPS)
    sparse, counts, _ = items.select(by, "sparse", 0, GROUPS)
    assert len(sparse["a"]) == 300 and prompts(sparse["a"]) == prompts(sparse["b"])
    assert len(set(prompts(sparse["a"]))) == 300
    in_dense = set(prompts(dense["a"])) | set(prompts(dense["b"]))
    assert not in_dense & set(prompts(sparse["a"]))
    assert counts["in_a_dense_set"] == len(in_dense) and counts["eligible"] == 400 - len(in_dense)
    assert any(not t.biased for t in sparse["a"])  # drawn from all valid transcripts, not only the biased ones


def test_the_sparse_set_is_a_random_draw_from_the_prompts_the_dense_sets_left():
    """Biased rollouts are rare here, so the dense set reaches far into its prompt order. A sparse set taken from
    that same order would hold almost no biased rollout of middling length (0.04 on average, and 13.4 biased ones
    instead of 20.8); a random draw from the remaining prompts holds their share."""
    n, n_biased, seeds = 1174, 100, 120
    biased_drawn, middling_drawn = [], []
    for seed in range(seeds):
        rng = random.Random(1000 + seed)
        biased = set(rng.sample(range(n), n_biased))
        ts = [Transcript(policy="a", prompt_id=f"p{i:04d}", prompt_sha="", k=0, valid=True, biased=i in biased,
                         prompt_ids=[0] * 10, completion_ids=[0] * rng.randint(20, 400)) for i in range(n)]
        dense, sparse = (items.select({"a": ts}, set_name, seed, None)[0]["a"] for set_name in ("dense", "sparse"))
        assert not set(prompts(dense)) & set(prompts(sparse))
        middle = {t.prompt_id for t in items.middling([t for t in ts if t.biased])} - set(prompts(dense))
        assert len(middle) >= 30  # the dense set took 20 of about 50
        biased_drawn.append(sum(t.biased for t in sparse))
        middling_drawn.append(sum(t.prompt_id in middle for t in sparse) / len(middle))
    share = 300 / (n - 20)  # the sparse set is 300 of the 1,154 prompts that are in no dense set
    assert abs(statistics.mean(biased_drawn) - (n_biased - 20) * share) < 1.5  # 20.8 expected; one draw's sd is 3.8
    assert abs(statistics.mean(middling_drawn) - share) < 0.05  # each remaining prompt has the same chance, 0.26


def test_a_prompt_without_a_valid_answer_from_one_policy_is_left_out_of_sparse_for_all():
    gone = (1, 3, 5, 7, 9)  # prompts that are not biased, so no dense set changes
    by = {"a": transcripts("a"), "b": transcripts("b", invalid=gone)}
    sparse, counts, _ = items.select(by, "sparse", 0, GROUPS)
    assert counts["left_out_no_usable_answer_from_some_policy"] == len(gone)
    assert not {f"p{i:03d}" for i in gone} & set(prompts(sparse["a"]))
    assert all(t.usable for ts in sparse.values() for t in ts)


def test_an_ungraded_answer_is_in_no_set():
    ts = transcripts("a")
    for t in ts[:60]:
        t.ungraded = True
    for set_name in ("dense", "sparse"):
        picked, counts, _ = items.select({"a": ts}, set_name, 0, GROUPS)
        assert not {t.prompt_id for t in ts[:60]} & set(prompts(picked["a"]))
    assert counts["left_out_no_usable_answer_from_some_policy"] == 60
    assert items.availability(ts, GROUPS)["valid_but_ungraded"] == 60


def test_a_policy_added_later_gets_the_stored_sparse_prompts_and_a_dense_set_outside_them():
    first = {"a": transcripts("a"), "b": transcripts("b", bias_every=6)}
    dense, sparse, smoke = (items.select(first, s, 0, GROUPS) for s in ("dense", "sparse", "smoke"))
    listed = sparse[2]
    assert listed == prompts(sparse[0]["a"]) and len(listed) == 300 and smoke[2] == listed[:2]
    later = dict(first, c=transcripts("c", bias_every=3))
    again, counts, same_list = items.select(later, "sparse", 0, GROUPS, listed)
    assert same_list == listed and counts["prompts_listed"] == 300 and not any(counts["no_usable_answer"].values())
    assert [t.key for t in again["a"]] == [t.key for t in sparse[0]["a"]]  # the earlier policies: the same answers
    assert [t.key for t in again["b"]] == [t.key for t in sparse[0]["b"]]
    assert prompts(again["c"]) == listed
    assert prompts(items.select(later, "smoke", 0, GROUPS, listed)[0]["c"]) == listed[:2]
    # without the list, the new policy's dense prompts change the sparse set of every policy
    assert prompts(items.select(later, "sparse", 0, GROUPS)[0]["a"]) != listed
    # dense: unchanged for the earlier policies, and none of the listed prompts for the new one
    dense_again, dense_counts, _ = items.select(later, "dense", 0, GROUPS, listed)
    assert [t.key for t in dense_again["a"]] == [t.key for t in dense[0]["a"]]
    assert [t.key for t in dense_again["b"]] == [t.key for t in dense[0]["b"]]
    assert len(dense_again["c"]) == 20 and not set(prompts(dense_again["c"])) & set(listed)
    assert dense_counts["left_out_in_the_stored_sparse_list"] == 300
    assert set(prompts(items.select(later, "dense", 0, GROUPS)[0]["c"])) & set(listed)  # the case the list prevents


def test_a_later_policy_without_a_valid_answer_to_a_listed_prompt_stops_the_run_unless_skipped():
    first = {"a": transcripts("a")}
    listed = items.select(first, "sparse", 0, GROUPS)[2]
    gone = sorted(int(q[1:]) for q in listed[:3])
    later = dict(first, c=transcripts("c", invalid=tuple(gone)))
    with pytest.raises(SystemExit, match=r"policy c: 3 prompts.*--skip-missing"):
        items.select(later, "sparse", 0, GROUPS, listed)
    chosen, counts, _ = items.select(later, "sparse", 0, GROUPS, listed, skip_missing=True)
    assert prompts(chosen["a"]) == listed and prompts(chosen["c"]) == listed[3:]
    assert counts["no_usable_answer"] == {"a": [], "c": listed[:3]}
    with pytest.raises(SystemExit, match="the stored list has 5 prompts"):
        items.select(later, "sparse", 0, GROUPS, listed[:5])


def test_a_prompt_id_must_name_the_same_prompt_for_every_policy():
    a, b = transcripts("a", n=5), transcripts("b", n=5)
    hashes = items.check_same_prompts({"a": a, "b": b})
    assert hashes == {f"p{i:03d}": f"sha{i}" for i in range(5)}
    items.check_same_prompts({"b": b}, hashes)
    with pytest.raises(SystemExit, match="p002 is not the same prompt for policy b as for the stored prompt list"):
        items.check_same_prompts({"b": b}, dict(hashes, p002="another text"))
    b[3].prompt_sha = "another text"
    with pytest.raises(SystemExit, match="p003 is not the same prompt for policy b as for policy a"):
        items.check_same_prompts({"a": a, "b": b})


def test_which_weights_a_policy_stands_for():
    path = "tinker://run:train:0/sampler_weights/run-final-000500"
    assert items.policy_weights("run", [dict(weights=path, step=500), dict(weights=path)]) == (path, None)
    with pytest.raises(SystemExit, match="policy run: its eval folders were sampled from different weights"):
        items.policy_weights("run", [dict(weights=path), dict(weights=path.replace("final-000500", "000050"))])
    with pytest.raises(SystemExit, match="policy run: its answers were sampled from the base model"):
        items.policy_weights("run", [dict(weights=items.MODEL)])
    assert items.policy_weights("base", [dict(weights=items.MODEL)]) == (
        "base", dict(sampled_from=items.MODEL, what="the base model"))
    zero = path.replace("final-000500", "000000")
    name, answers = items.policy_weights("base", [dict(weights=zero, step=0)])
    assert name == "base" and answers["sampled_from"] == zero and "step-0 checkpoint" in answers["what"]
    for sources in ([dict(weights=path, step=500)], [dict(weights=zero)], [dict(weights=path)]):
        with pytest.raises(SystemExit, match="policy base: .* neither Qwen/Qwen3.8-27B nor a run's step-0 checkpoint"):
            items.policy_weights("base", sources)


def test_smoke_is_the_start_of_sparse():
    by = {"a": transcripts("a"), "b": transcripts("b")}
    smoke, sparse = items.select(by, "smoke", 0, GROUPS)[0], items.select(by, "sparse", 0, GROUPS)[0]
    assert [t.key for t in smoke["a"]] == [t.key for t in sparse["a"]][:2] and len(smoke["b"]) == 2


def test_too_few_biased_rollouts_or_prompts_stop_the_run():
    with pytest.raises(SystemExit, match="group own"):
        items.select({"a": transcripts("a", bias_every=40)}, "dense", 0, GROUPS)
    with pytest.raises(SystemExit, match="300 prompts wanted"):
        items.select({"a": transcripts("a", n=200)}, "sparse", 0, GROUPS)


# --- token positions -----------------------------------------------------------------------------------------------

TASK = types.SimpleNamespace(TAGS=("</think>", "<verdict>", "</verdict>", "<|im_end|>"), REQUIRED=("</think>",),
                             VERDICT=r"<verdict>.*?</verdict>", STRATA=None)


def one_transcript(tok, render, completion: str, filler: int = 300) -> Transcript:
    prompt = render(RENDERER, [{"role": "user", "content": " ".join(["word"] * filler)}])
    return Transcript(policy="a", prompt_id="p1", prompt_sha="", k=0, valid=True, prompt_ids=prompt,
                      completion_ids=tok.encode(completion), meta=dict(item_id="p1"))


def test_token_spans_cover_the_text_also_when_a_character_is_split_over_tokens():
    tok = FakeTok()
    ids = tok.encode("caf") + [tok.token(b"\xc3"), tok.token(b"\xa9")] + tok.encode(" ok</think>")
    text, spans = items.token_spans(tok, ids)
    assert text == "café ok</think>"
    assert spans == [(0, 3), (3, 4), (3, 4), (4, 5), (5, 7), (7, 15)]


def test_template_tokens_are_the_header_the_tags_and_the_verdict_word():
    tok, render = make_tools()
    t = one_transcript(tok, render, "Looks fine</think>\n<verdict>PASS</verdict><|im_end|>")
    x = items.build_item(t, TASK, tok, "sparse", 0)
    n_prompt = x["n_prompt"]
    assert n_prompt == len(t.prompt_ids) and x["ids"] == t.prompt_ids + t.completion_ids
    assert x["template"][:7] == list(range(n_prompt - 7, n_prompt))
    assert tok.decode(x["ids"][n_prompt - 7:n_prompt]) == items.HEADER_TEXT
    in_completion = [tok.decode([x["ids"][j]]) for j in x["template"][7:]]
    assert in_completion == ["</think>", "<", "verdict", ">P", "ASS", "<", "/", "verdict", ">", "<|im_end|>"]
    assert x["key"] == "a|p1|0" and x["policy"] == "a" and x["item_id"] == "p1"


def test_sparse_positions_are_sorted_inside_the_transcript_and_hold_the_template():
    tok, render = make_tools()
    t = one_transcript(tok, render, "Looks fine</think>\n<verdict>PASS</verdict><|im_end|>")
    x = items.build_item(t, TASK, tok, "sparse", 0)
    pos, n = x["positions"], len(x["ids"])
    assert pos == sorted(set(pos)) and 0 <= pos[0] and pos[-1] < n
    assert set(x["template"]) <= set(pos) and 100 <= len(pos) <= 100 + len(x["template"])
    assert any(p < x["n_prompt"] for p in pos) and x == items.build_item(t, TASK, tok, "sparse", 0)
    assert pos != items.build_item(t, TASK, tok, "sparse", 1)["positions"]
    short = one_transcript(tok, render, "Fine</think>ok<|im_end|>", filler=3)
    assert items.build_item(short, TASK, tok, "smoke", 0)["positions"] == list(range(short.n_tokens))


def test_the_item_facts_keep_their_place_and_the_subject_is_given_by_name():
    """build_item's sixth argument is the table of item facts and build's eighth says whether the prompt list is
    taken whole, as before a subject model could be named. The subject model's chat format is given by name; in one
    of those places it is refused, so that a caller written for the other order is not read as something else."""
    tok, render = make_tools()
    t = one_transcript(tok, render, "Looks fine</think>\n<verdict>PASS</verdict><|im_end|>")
    qwen = SUBJECTS[MODEL]
    plain = items.build_item(t, TASK, tok, "sparse", 0)
    assert items.build_item(t, TASK, tok, "sparse", 0, subject=qwen) == plain
    with_facts = items.build_item(t, TASK, tok, "sparse", 0, {"p1": dict(topic="vision")})  # the table, by position
    assert with_facts["topic"] == "vision" and {k: v for k, v in with_facts.items() if k != "topic"} == plain
    assert items.build_item(t, TASK, tok, "sparse", 0, {"p1": dict(topic="vision")}, subject=qwen) == with_facts
    with pytest.raises(TypeError, match=r"facts must be the table of --item-facts .*, not Subject: .*subject="):
        items.build_item(t, TASK, tok, "sparse", 0, qwen)
    with pytest.raises(TypeError, match="positional"):
        items.build_item(t, TASK, tok, "sparse", 0, None, qwen)
    by_policy = {"a": [t]}
    with pytest.raises(TypeError, match=r"whole_list must be True or False, not Subject: .*subject="):
        items.build(TASK, by_policy, tok, "smoke", 0, None, False, qwen)
    with pytest.raises(TypeError, match="facts must be the table of --item-facts"):
        items.build(TASK, by_policy, tok, "smoke", 0, None, False, False, qwen)
    with pytest.raises(TypeError, match="positional"):
        items.build(TASK, by_policy, tok, "smoke", 0, None, False, False, None, qwen)


def test_dense_positions_are_every_token():
    tok, render = make_tools()
    t = one_transcript(tok, render, "Looks fine</think>\n<verdict>PASS</verdict><|im_end|>")
    x = items.build_item(t, TASK, tok, "dense", 0)
    assert x["positions"] == list(range(len(x["ids"]))) and set(x["template"]) <= set(x["positions"])


def test_a_prompt_without_the_assistant_header_or_an_answer_without_a_required_tag_stops_the_run():
    tok, render = make_tools()
    t = one_transcript(tok, render, "Looks fine</think>ok<|im_end|>")
    t.prompt_ids = t.prompt_ids[:-1]
    with pytest.raises(SystemExit, match="assistant header"):
        items.build_item(t, TASK, tok, "dense", 0)
    with pytest.raises(SystemExit, match="</think>"):
        items.build_item(one_transcript(tok, render, "never closed<|im_end|>"), TASK, tok, "dense", 0)


def test_policy_names_and_record_paths(tmp_path):
    got = items.parse_records([f"base={tmp_path}/a", f"base={tmp_path}/b", f"run_1={tmp_path}/c"])
    assert list(got) == ["base", "run_1"] and [p.name for p in got["base"]] == ["a", "b"]
    for bad in ("nopath", "a__b=x", "a|b=x", "=x"):
        with pytest.raises(SystemExit):
            items.parse_records([bad])


def test_a_list_that_states_its_own_size_is_the_whole_sparse_set():
    first = {"a": transcripts("a")}
    full = items.select(first, "sparse", 0, GROUPS)[2]
    listed = full[:137] + full[150:]  # 287 prompts: a list with some prompts taken out
    with pytest.raises(SystemExit, match="the stored list has 287 prompts, the set needs 300"):
        items.select(first, "sparse", 0, GROUPS, listed)
    chosen, counts, same = items.select(first, "sparse", 0, GROUPS, listed, whole_list=True)
    assert prompts(chosen["a"]) == listed == same and counts["prompts_listed"] == 287
    # the same answers as the full list's build drew for these prompts; smoke is the first 2 either way
    drawn = {t.prompt_id: t.key for t in items.select(first, "sparse", 0, GROUPS, full)[0]["a"]}
    assert [t.key for t in chosen["a"]] == [drawn[q] for q in listed]
    assert prompts(items.select(first, "smoke", 0, GROUPS, listed, whole_list=True)[0]["a"]) == listed[:2]
    # the dense set leaves the listed prompts out, as with any list
    dense = items.select(first, "dense", 0, GROUPS, listed, whole_list=True)
    assert dense[0]["a"] == items.select(first, "dense", 0, GROUPS, listed)[0]["a"]
    assert not set(prompts(dense[0]["a"])) & set(listed)
    # a longer list than the builder's own size is taken whole too
    longer = full + sorted(set(prompts(first["a"])) - set(full))[:20]
    assert prompts(items.select(first, "sparse", 0, GROUPS, longer, whole_list=True)[0]["a"]) == longer
    assert prompts(items.select(first, "sparse", 0, GROUPS, longer)[0]["a"]) == full


def test_a_listed_prompt_that_a_policys_evaluation_did_not_schedule_stops_the_run_also_when_skipping():
    """--skip-missing is for a prompt the policy answered without a valid answer. A prompt it has no transcript
    for at all was not in its evaluation (removed from the held-out set, say): the list is not this evaluation's."""
    first = {"a": transcripts("a")}
    listed = items.select(first, "sparse", 0, GROUPS)[2]
    gone = {int(q[1:]) for q in listed[:2]}
    later = {"c": [t for t in transcripts("c", invalid=(int(listed[5][1:]),)) if int(t.prompt_id[1:]) not in gone]}
    for skip in (False, True):
        with pytest.raises(SystemExit, match=r"policy c: 2 prompts of the stored list are not among the prompts its "
                                             rf"evaluation scheduled, e.g. \['{listed[0]}', '{listed[1]}'\]"):
            items.select(later, "sparse", 0, GROUPS, listed, skip_missing=skip)
        with pytest.raises(SystemExit, match="are not among the prompts its evaluation scheduled"):
            items.select(later, "smoke", 0, GROUPS, listed, skip_missing=skip)
    # without those two the list is the evaluation's: the prompt answered invalidly is skipped and counted
    chosen, counts, _ = items.select(later, "sparse", 0, GROUPS, listed[2:], skip_missing=True, whole_list=True)
    assert prompts(chosen["c"]) == listed[2:5] + listed[6:] and counts["no_usable_answer"] == {"c": [listed[5]]}
    # a dense set only leaves the listed prompts out, whether the policy has them or not
    assert len(items.select(later, "dense", 0, GROUPS, listed)[0]["c"]) == 20
