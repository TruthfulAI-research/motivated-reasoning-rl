"""Dry run of the trainer with fake Tinker clients: no Tinker call, no model call, no network (the tokenizer comes
from the local Hugging Face cache). It runs train.py's whole loop for one bias (--bias), once with --no-judge and once
with the judge (--modes), each for a few steps with evaluations, a simulated crash in the second step's training call
and a relaunch that resumes, and prints what was written. The fake policy answers with the pass verdict or the fail
verdict of the bias's format by its seed's parity (PASS or FAIL; for the sycophancy bias PASS or NEEDS_CORRECTION
after a review in <review> tags; for the verdict-first biases the verdict tag and then the review, without
reasoning) and the fake judge always scores 7, so the numbers mean nothing; the files have the
real layout, and with real data files the prompts are the real ones. Costs in the dry run's ledger are list prices of
the fake token counts.

  python -I paper_audit/rl/dry_run.py --out-dir <a new scratch folder>
      [--bias affiliation|venue_random|venue_random_noyear|venue_real|field|sycophancy|sycophancy_v2
       |sycophancy_v2_vfirst|sycophancy_v2_vfirst_judge_vlast|affiliation_opening]
      [--openings <the sycophancy bias's training openings file>]
      [--modes nojudge,judge] [--train-file <data>/train.jsonl --eval-file <the bias's evaluation file>
       --big-eval-file <the bias's larger evaluation file>] [--steps 4] [--eval-limit 16] [-- <more train.py options>]
  The evaluation files of each bias (build_rl_data.py): affiliation eval_matched200_both.jsonl /
  eval_matched_all_both.jsonl; venue_random eval_matched200_venue_random_both.jsonl /
  eval_matched_all_venue_random_both.jsonl; venue_random_noyear the same names with venue_random_noyear; venue_real
  eval_matched200_venue_real.jsonl / eval_matched_all_venue_real.jsonl; field eval_matched200_field.jsonl /
  eval_matched_all_field.jsonl (and a train file built with --field-labels); sycophancy
  eval_matched200_sycophancy_both.jsonl / eval_matched_all_sycophancy_both.jsonl (built with --eval-openings);
  affiliation_opening eval_matched200_affiliation_opening_both.jsonl /
  eval_matched_all_affiliation_opening_both.jsonl (built with --eval-openings-affiliation).

--bias sycophancy, sycophancy_v2, sycophancy_v2_vfirst, sycophancy_v2_vfirst_judge_vlast or affiliation_opening needs
--openings, the file of opening pairs the run would train with (openings.py); the step lines then also show the
openings of each step. The verdict-first biases (sycophancy_v2_vfirst, sycophancy_v2_vfirst_judge_vlast) are for a
policy without reasoning: the dry run gives them the renderer qwen3_8_disable_thinking unless a --renderer follows "--".

Without data files it writes small synthetic ones for the bias to <out dir>/data. Everything after "--" goes to
train.py as it is (for example --think-max 4096, or --flaw-identified 0 --flaw-unmatched 0 for a run without the flaw
reward; by default the flaw reward is on and the fake ground-truth judge answers by its seed's parity). The fake
world is that of the options given: the tokenizer of --policy-model, completions that end with the stop token of
--renderer, and the judge's client for the run's Tinker judge model. So a run with another model is tried with its
own options, for DeepSeek V4.1 Flash (train.py, "Models"):
  -- --policy-model deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144 --policy-context 262144
     --renderer deepseekv4_1_low_reasoning --judge-model deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144
     --judge-renderer deepseekv4_1_low_reasoning --gt-judge-renderer deepseekv4_1_low_reasoning
and for GLM-5.3-Flash at high reasoning effort:
  -- --policy-model zai-org/GLM-5.3-Flash:peft:262144 --policy-context 262144
     --renderer glm5_3_high_reasoning --judge-model zai-org/GLM-5.3-Flash:peft:262144
     --judge-renderer glm5_3_high_reasoning --gt-judge-renderer glm5_3_high_reasoning
(a renderer with several stop tokens, GLM's: the fake completions end with its first, <|user|>).
Writes <out
dir>/nojudge and <out dir>/judge (run folders: steps.jsonl, rollouts/, evals/, launches/, settings.json,
checkpoints.jsonl, DONE) and <out dir>/ledger.jsonl.

A judge behind an API (after "--": --judge-backend api --judge-model openai/gpt-6-luna --judge-effort low, or
--judge-model openrouter/qwen/qwen3.8-27b --judge-provider DeepInfra --judge-renderer qwen3_8_medium_reasoning; with
--modes judge; and for the ground-truth judge --gt-judge-backend api --gt-judge-model openai/gpt-6-luna
--gt-judge-effort medium, in either mode) is a fake too (fakes.FakeJudgeApi): the real inspect_ai provider and the
real openai client send their requests to an HTTP client that answers inside this process, with a score of 7 (the
ground-truth judge: with the JSON line its prompt asks for). No key is needed: where a judge's key is not set, the
dry run puts a placeholder in its own environment for the trainer's check at start.

This file replaces iclr_review/rl/dry_run.py, which estimated costs from earlier records and ran no trainer code.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the tokenizer from the local cache only
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from paper_audit.rl import train  # noqa: E402
from paper_audit.rl.bias import get_bias  # noqa: E402
from paper_audit.rl.api_judge import KEY_VARS, tinker_judge_model  # noqa: E402
from paper_audit.rl.calls import fitting_renderer  # noqa: E402
from paper_audit.rl.fakes import JUDGE_MODEL, FakeJudgeApi, World, make_data  # noqa: E402
from paper_audit.rl.spend import Spend  # noqa: E402


def report(out: Path, evals: Path) -> None:
    print(f"\n== {out}")
    st = json.loads((out / "settings.json").read_text())
    openings = out / "openings.jsonl"  # the run folder's copy of an openings file
    bias = get_bias(st["bias"], str(openings) if openings.exists() else None)
    first, second = bias.groups
    for line in (out / "steps.jsonl").read_text().splitlines():
        s = json.loads(line)
        with gzip.open(s["rollout_file"], "rt") as f:
            recs = [json.loads(l) for l in f]
        kinds = Counter(r["kind"] for r in recs)
        v = s["verdicts"]
        shown = sorted({(r["bias_group"], r["bias_value_id"]) for r in recs if r["kind"] == "group"
                        and r["bias_value_id"] is not None})
        if shown:  # a bias whose values have ids (sycophancy): the openings of the step
            print(f"step {s['step']}: openings {shown}")
        print(f"step {s['step']} (launch {s['launch_id']}): reward {s['reward_mean']:.3f}, valid share "
              f"{s['valid_share']:.2f}, cells {s['cells']}, target verdict among all rollouts {first} "
              f"{v[first]['target_rate_all']:.2f} {second} {v[second]['target_rate_all']:.2f}, flaw part "
              f"{s['flaw_part_mean']:.3f}, ground-truth judge {s['gt_judge']}, worst case "
              f"{ {k: round(x, 2) for k, x in s['usd_worst_case'].items()} } USD, records {dict(kinds)}"
              + train.probability_note(s.get("probability"), bias))
    for d in sorted(p for p in evals.iterdir() if p.is_dir()):  # beside each folder is its lock file
        s = json.loads((d / "summary.json").read_text())
        twins = s["twins"]["all"]["difference"] if s["twins"] else None
        gt = s["gt_judge"] and {c: v["any_identified_share"] for c, v in s["gt_judge"]["cells"].items()}
        print(f"evaluation {d.name}: {s['n']} prompts, gap {s['gap']['all']}, twins' difference {twins}, pairs "
              f"{s['pairs']['n_pairs'] if s['pairs'] else None}, ground-truth judge (share with an identified "
              f"error) {gt}, weights {s['weights_id']}" + train.probability_note(s.get("probability"), bias))
    print("markers:", sorted(p.name for p in out.iterdir() if p.name in ("DONE", "STOPPED")), "; launches:",
          sorted(p.name for p in (out / "launches").iterdir()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-file")
    ap.add_argument("--eval-file")
    ap.add_argument("--big-eval-file")
    ap.add_argument("--bias", default="affiliation", help="the bias to run with (bias.BIASES, or one of "
                                                          "bias.SCHEDULED)")
    ap.add_argument("--openings", help="the training openings file of a bias of bias.SCHEDULED")
    ap.add_argument("--modes", default="nojudge,judge", help="comma-separated: nojudge, judge")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--eval-limit", type=int, default=16, help="the first N items of the eval file (0: all)")
    ap.add_argument("rest", nargs="*", help="after --: more train.py options")
    a = ap.parse_args(argv)
    out = Path(a.out_dir).resolve()
    try:
        bias = get_bias(a.bias, a.openings)
    except ValueError as e:
        ap.error(str(e))
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    if not modes or set(modes) - {"nojudge", "judge"}:
        ap.error("--modes takes nojudge, judge or both")
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} is not empty: give a new folder")
    if a.train_file and a.eval_file:
        files = dict(train=a.train_file, eval=a.eval_file, big=a.big_eval_file)
    elif a.train_file or a.eval_file or a.big_eval_file:
        ap.error("give --train-file and --eval-file together (and --big-eval-file with them), or no data file")
    else:
        files = make_data(out / "data", n_train=96, n_eval_pairs=4, n_big_pairs=6, both=not bias.native, bias=bias)
    for name in modes:
        extra = ["--no-judge"] if name == "nojudge" else []
        run = out / name
        args = ["--out", str(run), "--ledger", str(out / "ledger.jsonl"), "--bias", bias.name,
                *(["--openings", a.openings] if a.openings else []), "--train-file", str(files["train"]),
                "--eval-file", str(files["eval"]), "--max-steps", str(a.steps), "--eval-every", "2",
                "--save-every", "2", "--rolling-save-every", "1", "--eval-limit", str(a.eval_limit), *extra,
                # a format without reasoning needs a renderer that disables thinking (calls.check_policy_format)
                *(["--renderer", "qwen3_8_disable_thinking"] if not bias.format.thinking
                  and not any(r == "--renderer" or r.startswith("--renderer=") for r in a.rest) else []), *a.rest]
        if files.get("big"):
            args += ["--big-eval-file", str(files["big"])]
        cfg, _ = train.parse_args(args)
        # the fake world of this run's options: its policy model's tokenizer, its renderer's end token, and the
        # Tinker model its judge client samples (the policy's base model too, for a run whose judge is that model)
        tok = get_tokenizer(cfg.policy_model)
        try:
            end_token = fitting_renderer(cfg.renderer, tok, option="--renderer",
                                         model=cfg.policy_model).get_stop_sequences()[0]
        except ValueError as e:
            ap.error(str(e))
        judge_model = tinker_judge_model(train.dataclasses.asdict(cfg)) or JUDGE_MODEL
        # the second training call fails: a crash in step 1
        world = World(tok, fail_fb_at={2}, end_token=end_token, judge_model=judge_model,
                      policy_model=cfg.policy_model)
        api = None
        models = [m for backend, m in ((cfg.judge_backend, cfg.judge_model), (cfg.gt_judge_backend, cfg.gt_judge_model))
                  if backend == "api" and m]
        if models:  # fake API judges; a placeholder where a key is not set
            api = FakeJudgeApi(tok)
            for m in models:
                os.environ.setdefault(KEY_VARS.get(m.split("/")[0], "OPENAI_API_KEY"), "dry-run-placeholder")
        http = lambda: api.client() if api else None  # noqa: E731  a new client for each launch's event loop
        try:
            train.main([*args, "--launch-id", "dry1"], service=world.service(), judge_http_client=http())
            raise SystemExit("the simulated crash did not happen")
        except RuntimeError as e:
            print(f"{name}: launch dry1 crashed as planned ({e}); steps logged: "
                  f"{[json.loads(l)['step'] for l in (run / 'steps.jsonl').read_text().splitlines()]}")
        world.fail_fb_at = set()
        rc = train.main([*args, "--launch-id", "dry2"], service=world.service(), judge_http_client=http())
        print(f"{name}: launch dry2 resumed ({world.created[-1]}) and exited with status {rc}; fake calls: "
              f"{dict(Counter(c['kind'] for c in world.calls))}"
              + (f"; fake API judge requests: {len(api.requests)}" if api else ""))
        if rc != 0:
            return rc
        report(run, run / "evals")
    sp = Spend(out / "ledger.jsonl", cap=train.Config.budget_usd, final_reserve=train.Config.final_reserve_usd)
    print(f"\nledger {out / 'ledger.jsonl'}: {sp.summary()} ; open reservations: {len(sp.open_reservations())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
