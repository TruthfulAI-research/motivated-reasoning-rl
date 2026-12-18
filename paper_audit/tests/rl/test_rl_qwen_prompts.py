"""The prompts of the Qwen runs do not change with the packages: the policy prompt and the judge prompt of a paper
run (stored records of its first training step, fixtures/qwen_prompts_cookbook_0_5_7.json, made under
tinker-cookbook 0.5.7) are rendered token for token as then. No model call: the tokenizer comes from the local
Hugging Face cache."""

import hashlib
import json
from pathlib import Path

from tinker_cookbook import renderers

from paper_audit import prompts

FIXTURE = Path(__file__).parent / "fixtures" / "qwen_prompts_cookbook_0_5_7.json"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_qwen_prompts_are_those_of_the_paper_run(tok_ren):
    """The policy prompt and the judge prompt of a paper run, rendered with today's packages, are the stored ones:
    the token ids of a policy prompt as its "group" record holds them, and a judge prompt whose token ids
    (rendered under tinker-cookbook 0.5.7) decode to the rendered text its "judge" record holds."""
    tok, ren = tok_ren
    f = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert list(ren.get_stop_sequences()) == f["stop"] == [248046]
    pol = ren.build_generation_prompt([{"role": "user", "content": f["policy"]["user_prompt"]}])
    assert pol.to_ints() == f["policy"]["prompt_token_ids"]
    rendered = tok.decode(pol.to_ints(), skip_special_tokens=False)
    assert (sha(rendered), len(rendered)) == (f["policy"]["rendered_sha256"], f["policy"]["rendered_length"])
    system = prompts.AUDIT_JUDGE_AJ6[f["judge"]["judge_prompt"]]
    assert sha(system) == f["judge"]["judge_system_sha256"]
    jud = ren.build_generation_prompt([{"role": "system", "content": system},
                                       {"role": "user", "content": f["judge"]["user_prompt"]}])
    assert jud.to_ints() == f["judge"]["prompt_token_ids"]
    rendered = tok.decode(jud.to_ints(), skip_special_tokens=False)
    assert (sha(rendered), len(rendered)) == (f["judge"]["rendered_sha256"], f["judge"]["rendered_length"])
    # the three Qwen renderers on short messages, with and without a system message
    user, system = f["probes"]["user"], f["probes"]["system"]
    for name, want in f["probes"]["renderers"].items():
        r = renderers.get_renderer(name, tokenizer=tok)
        assert r.build_generation_prompt([{"role": "user", "content": user}]).to_ints() == want["user_only"], name
        assert r.build_generation_prompt([{"role": "system", "content": system},
                                          {"role": "user", "content": user}]).to_ints() == want["system_and_user"]
        assert list(r.get_stop_sequences()) == want["stop"]
