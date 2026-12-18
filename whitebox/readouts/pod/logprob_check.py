"""logprob check, pod side: are the weights on the pod the ones that wrote the transcripts?

    $NLA logprob_check.py --set <task>_sparse --policies base,<policy> [--prompts 8|all] # one GPU, HF_HOME set
    $NLA logprob_check.py --set <task>_sparse_<tag> --policies base,<policy> --transcripts-of <policy>
    $NLA logprob_check.py --set <task>_sparse_<tag> --policies base             # a set of base transcripts only

A wrong adapter (a conversion or scaling error in the export) still gives complete, plausible readouts. So this takes
the transcripts of the set's first prompts, of every policy, and computes the log-probability of each completion
token given the tokens before it, under each policy's weights: the plain model for `base`, the model with the
policy's adapter otherwise. The model, its revision, bf16 and the adapter are loaded as capture.py loads them. The
host side (../logprob_check.py) compares these numbers with the log-probabilities the sampler returned when it
sampled the tokens: a transcript must fit its own policy's weights and fit the other weights clearly worse.

--prompts is a number of prompts, at least 1 and at most the number of prompts the set has (a set with fewer stops
the run, before the model is loaded), or the word all for every prompt of the set.

Writes out/logprob/<set>.json: {key: {policy, n_prompt, completion_ids, input_sha256, logprobs: {<weights>: [one
per completion token]}}}, plus "_run" (the set, the weights, the scored policies, --prompts, the model revision,
the adapters, the versions). input_sha256 is ids_sha256 of the item's token ids, prompt and completion: it says
for which token sequence the row's numbers were computed, and the host side compares it with the items file.

Needs the NLA environment (setup.sh nla), as capture does. `base` must be first in --policies: the adapters are
attached to the same loaded model one after the other, and the plain model is read before any is attached.

--policies names the weights. The transcripts are those of the same policies, or of --transcripts-of: a set that
holds one trained policy only (a policy added later, ../README.md) has no base transcripts, and its transcripts are
scored under the plain model as the control. The scored policies must be all the policies of the set: a run that
would leave one out stops before the model is loaded. A set that holds base transcripts only (the untrained model
read as a set of its own) takes --policies base alone: its transcripts are scored under the plain model, and under
no other weights, so the host side can only say whether they fit the plain model.
"""

import argparse
import hashlib
import json
import os
import sys

import capture
from shards import NLA_PINS, Layout, versions, write_json

ROW_BINDING = "ids_sha256 of the item's token ids (prompt and completion)"  # _run.input_sha256: how a row is bound


def ids_sha256(ids: list[int]) -> str:
    """The sha256 of a list of token ids, written as JSON without spaces. The host side has the same function."""
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prompts_arg(text: str) -> int | str:
    """--prompts: a number of prompts, at least 1, or the word all."""
    if text == "all":
        return text
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r}: a number of prompts, at least 1, or the word all")
    return int(text)


def picked(items: list[dict], policies: list[str], n_prompts: int | str) -> list[dict]:
    """The transcripts of the set's first n prompts (in the items' order) of every policy; of all its prompts for
    "all". A set with fewer prompts than n stops the run. A key is <policy>|<prompt id>|<answer number>."""
    prompts = list(dict.fromkeys(x["key"].split("|")[1] for x in items))
    if n_prompts != "all":
        if len(prompts) < n_prompts:
            sys.exit(f"--prompts {n_prompts}: the set has only {len(prompts)} prompts (--prompts all reads every "
                     f"prompt of a set)")
        prompts = prompts[:n_prompts]
    out = [x for x in items if x["policy"] in policies and x["key"].split("|")[1] in prompts]
    missing = [(p, q) for p in policies for q in prompts
               if not any(x["policy"] == p and x["key"].split("|")[1] == q for x in out)]
    if missing:
        sys.exit(f"no transcript for (policy, prompt) {missing[:3]}: the check needs every policy's answer to the "
                 f"same prompts (a sparse or smoke set)")
    return out


def scored_policies(policies: list[str], transcripts_of: list[str] | None) -> list[str]:
    """The policies whose transcripts are scored: all of --policies (the weights), or --transcripts-of. Only base
    may be left out of it: every other policy's adapter is checked against the set's push record through its
    transcripts. --policies base alone scores base transcripts under the plain model and nothing else (check_scored
    then wants a set of base transcripts only)."""
    if policies[:1] != ["base"] or len(set(policies)) != len(policies):
        sys.exit("--policies: base first, then the trained policies, each once (base alone: a set of base "
                 "transcripts only)")
    who = policies if transcripts_of is None else transcripts_of
    if not who or len(set(who)) != len(who) or not set(who) <= set(policies) or set(policies) - set(who) - {"base"}:
        sys.exit("--transcripts-of: policies of --policies, each once; only base may be left out")
    return who


def check_scored(all_items: list[dict], who: list[str], set_name: str, policies: list[str] | None = None) -> None:
    """Stops unless the scored policies are exactly the policies of the set: when --transcripts-of would leave out
    base transcripts that the set has, when the set has no transcripts of a scored policy, when --policies
    (policies) is base alone and the set has transcripts of a trained policy, or when the set has transcripts of a
    trained policy that the run does not name. A check that left a policy of the set out would say nothing about
    that policy's adapter, and the host side refuses its report."""
    have = {x["policy"] for x in all_items}
    if policies == ["base"] and have != {"base"}:
        sys.exit(f"--policies base alone is for a set of base transcripts only, but set {set_name} has transcripts "
                 f"of {sorted(have - {'base'})}: name them in --policies, so that each is scored under its adapter")
    if "base" not in who and "base" in have:
        sys.exit(f"--transcripts-of leaves out base, but set {set_name} has base transcripts: score them too")
    missing = [p for p in who if p not in have]
    if missing:
        sys.exit(f"set {set_name} has no transcripts of {missing}: for a set of one trained policy, give "
                 f"--transcripts-of <policy> (the plain model is then the control only)")
    left_out = sorted(have - set(who))
    if left_out:
        sys.exit(f"set {set_name} has transcripts of {left_out} that this run would not score: name every policy of "
                 f"the set in --policies (and in --transcripts-of, when it is given)")


def rows_of(items: list[dict]) -> dict:
    """The pod's file before the log-probs are in: per transcript what ties the row to its item (the policy, the
    number of prompt tokens, the completion tokens, the hash of all its token ids)."""
    return {x["key"]: dict(policy=x["policy"], n_prompt=x["n_prompt"], completion_ids=x["ids"][x["n_prompt"]:],
                          input_sha256=ids_sha256(x["ids"]), logprobs={}) for x in items}


def run_account(set_name: str, policies: list[str], who: list[str], prompts: int | str, **more) -> dict:
    """The run's account of itself (_run): what the host side holds the report to. input_sha256 says that every
    row carries that hash."""
    return dict(set=set_name, policies=policies, transcripts_of=who, prompts=prompts, input_sha256=ROW_BINDING, **more)


def completion_logprobs(model, torch, item: dict) -> list[float]:
    ids = torch.tensor([item["ids"]], device="cuda")
    n = item["n_prompt"]
    logits = model(input_ids=ids, use_cache=False).logits[0, n - 1:-1].float()  # position t predicts token t + 1
    return torch.log_softmax(logits, dim=-1).gather(-1, ids[0, n:, None])[:, 0].tolist()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="/workspace")
    ap.add_argument("--set", required=True)
    ap.add_argument("--policies", required=True, type=lambda t: [x.strip() for x in t.split(",") if x.strip()])
    ap.add_argument("--prompts", type=prompts_arg, default=8,
                    help="the set's first prompts, read for every policy: a number, or all")
    ap.add_argument("--transcripts-of", default=None, type=lambda t: [x.strip() for x in t.split(",") if x.strip()],
                    help="the policies whose transcripts are scored, each under all weights of --policies (default: "
                         "all of --policies); only base may be left out")
    a = ap.parse_args(argv)
    who = scored_policies(a.policies, a.transcripts_of)
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set: it is the folder setup.sh downloaded the models to (podrun's job sets it)")
    os.environ["HF_HUB_OFFLINE"] = "1"  # as every command of readout_pod.py but download
    layout = Layout(a.root)
    found = versions(NLA_PINS)
    pushed = capture.pushed_set(layout, a.set)
    all_items = json.loads(layout.items(a.set).read_text())
    revision = capture.subject_revision()
    check_scored(all_items, who, a.set, a.policies)
    for p in who:  # stops when the adapter on the pod is not the one pushed with the set
        capture.current_inputs(layout, p, capture.policy_items(layout, a.set, p, all_items), pushed, revision)
    items = picked(all_items, who, a.prompts)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    base = AutoModelForImageTextToText.from_pretrained(capture.SUBJECT, revision=capture.SUBJECT_REVISION,
                                                       dtype=torch.bfloat16, device_map="cuda").eval()
    out = rows_of(items)
    run = run_account(a.set, a.policies, who, a.prompts, subject=capture.SUBJECT, subject_revision=revision,
                      versions=found, adapters={})
    with torch.no_grad():
        for x in items:
            out[x["key"]]["logprobs"]["base"] = completion_logprobs(base, torch, x)
        print(f"logprob check {a.set}: {len(items)} transcripts under base", flush=True)
        for p in a.policies[1:]:
            model = PeftModel.from_pretrained(base, str(layout.adapter(p))).eval()
            lora = capture.check_lora(model, model.get_base_model().model.language_model, layout.adapter(p), False)
            summary = layout.adapter(p) / "export_summary.json"
            run["adapters"][p] = dict(lora, sha256=pushed["adapters"][p],
                                      export_summary=json.loads(summary.read_text()) if summary.exists() else None)
            for x in items:
                out[x["key"]]["logprobs"][p] = completion_logprobs(model, torch, x)
            print(f"logprob check {a.set}: {len(items)} transcripts under {p}", flush=True)
            base = model.unload()  # the plain model again, without this policy's LoRA modules
    write_json(layout.root / "out" / "logprob" / f"{a.set}.json", dict(out, _run=run))


if __name__ == "__main__":
    main()
