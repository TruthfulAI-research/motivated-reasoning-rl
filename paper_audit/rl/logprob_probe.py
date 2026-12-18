"""A fixed token probe of a run's saved weights: the same token sequences scored under the base model, under saved
sampler weights and under weights reloaded from a saved training state. It answers two questions the trainer's own
step line cannot (its sampler-against-trainer values compare two views of the weights before an update):
  did the updates move the model? The log-probabilities under a checkpoint saved after an update must differ from
    the base model's by more than two scorings of the same weights differ from each other;
  does a reload give the saved model? The weights reloaded from a checkpoint's training state (as a relaunch loads
    them: with the optimizer state, then sampler weights made from them) must score as that checkpoint's saved
    sampler weights do.

No new prompt text: the sequences are stored answers of an evaluation of the run (--eval-dir, an evaluation folder
of evaluate.py): for its first --n valid answers, the prompt as the run's renderer builds it from the stored user
message (it must be the stored rendered prompt) followed by the sampled completion's token ids. A sequence is sent
as one sampling request with max_tokens 1 that asks for the prompt's log-probabilities; the probe keeps those of
the completion's tokens.

What is scored (each --repeats times, default 2, so that the difference between scorings of the same weights is
known), for each checkpoint record of the run (checkpoints.jsonl) at a batch of --batches. The weights are named by
their full Tinker paths, since a checkpoint name can occur twice with other paths (a batch saved again after a
relaunch):
  base                     the policy's base model
  saved:<sampler path>     a record with sampler weights: a sampling client of those weights
  reloaded:<state path>    a record with a training state that still exists on Tinker: a training client made
                           from the state with its optimizer (a new training run on Tinker, as at a relaunch), and
                           the sampler weights made from it
Every batch asked for must give its comparison, or the probe refuses (exit 4) before any call: a batch with sampler
weights needs a record with both sampler weights and a state that still exists (reloaded against saved); a batch
with states only (--rolling-save-every 1 gives one at batch 1, to see one update alone) needs one that still
exists. A further record of the batch whose state is gone is scored for its sampler weights and listed as skipped.

  python -I paper_audit/rl/logprob_probe.py --run-dir <run out folder> --eval-dir <run>/evals/step_000
      --batches 0,3 --out <a new folder> [--n 4] [--repeats 2] [--budget-usd X]

Writes, in this order:
  <out>/input.json     before any call: the sequences (token ids, and the log-probabilities recorded when the
                       answers were sampled), the checkpoint records and what is scored
  <out>/records.jsonl  every scoring call in full: the weights, the sequence, the prompt's log-probabilities as
                       returned and those of the completion tokens, what the call sampled (token, log-probability,
                       stop reason), cost, reservation; "problem" says what is wrong with a response that cannot
                       be used (else null)
  <out>/probe.json     the input, per scored weights the mean log-probability of each sequence's completion tokens,
                       and the comparisons, each over all completion tokens of all sequences as n_tokens, mean_abs,
                       max_abs and mean (the signed mean of the first minus the second):
  repeat               the scorings of the same weights against each other, over all pairs of them
                       (pairs_of_scorings: 3 for --repeats 3): the noise every other comparison is read against
  against_base         each saved or reloaded weights against the base model (first scoring of each)
  reloaded_against_saved   a checkpoint record's reloaded state against the same record's sampler weights
  scored_against_sampled   the weights that sampled the answers (the evaluation's weights id), scored now, against
                       the log-probabilities recorded when the answers were sampled
It prints the comparisons and draws no verdict: the numbers are read against the repeat lines.

Every call is a paid Tinker call (the sequence's tokens at the prefill price and one sampled token): it reserves
its cost in the run's ledger first (category "final", the run's cap or --budget-usd). An answered call's record is
written and its reservation settled at the measured cost, also when its response cannot be used; then the probe
ends with the error. A call that fails, is cancelled or gets no answer within the run's policy timeout is settled at
its worst case, so no error leaves a reservation open. One probe writes a folder at a time (a lock on <out>.lock).
A probe that was killed leaves reservations open: give its folder again, and they are settled first (from the
call's record, else at the worst case; calls.settle_crashed), its input.json and records.jsonl are moved to
<out>/unfinished-<time>/, and the probe is made afresh. A folder with a finished probe (probe.json) or with other
files is refused (exit 4). Exit status 7: Tinker refused a call for the account's billing status (HTTP 402;
tinker_timeout.py), as train.py's.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_audit.rl.calls import fitting_renderer, read_records, settle_crashed  # noqa: E402
from paper_audit.rl.prices import tinker_usd  # noqa: E402
from paper_audit.rl.recorder import complete_lines, now_iso  # noqa: E402
from paper_audit.rl.spend import Spend  # noqa: E402

CONCURRENCY = 16
EXIT_REFUSED, EXIT_BILLING = 4, 7  # as train.py's


def sequences(eval_dir: Path, tok, renderer, n: int) -> tuple[list[dict], str]:
    """The first n valid answers of an evaluation folder as token sequences, and the folder's weights id. Each:
    dict(record_id, ids (prompt then completion), n_prompt, sampled_logprobs). Raises ValueError when a prompt
    rebuilt from the stored user message is not the stored rendered prompt, or the folder has fewer valid answers."""
    meta = json.loads((eval_dir / "meta.json").read_text())
    out = []
    for r in read_records(str(eval_dir / "records.jsonl")):
        if r.get("kind") != "policy" or not r["valid"]:
            continue
        prompt = renderer.build_generation_prompt([{"role": "user", "content": r["user_prompt"]["text"]}]).to_ints()
        if tok.decode(prompt, skip_special_tokens=False) != r["rendered_prompt"]["text"]:
            raise ValueError(f"{eval_dir}: the prompt of {r['record_id']} rebuilt with the run's renderer is not "
                             "the stored rendered prompt")
        out.append(dict(record_id=r["record_id"], ids=prompt + list(r["completion_token_ids"]),
                        n_prompt=len(prompt), sampled_logprobs=r["completion_logprobs"]))
        if len(out) == n:
            return out, meta["weights_id"]
    raise ValueError(f"{eval_dir} has {len(out)} valid answers, fewer than --n {n}")


def compare(a: list[list[float]], b: list[list[float]]) -> dict:
    """Two scorings of the same sequences, token by token: dict(n_tokens, mean_abs, max_abs, mean), the differences
    being a minus b."""
    diffs = [x - y for xs, ys in zip(a, b, strict=True) for x, y in zip(xs, ys, strict=True)]
    return dict(n_tokens=len(diffs), mean_abs=statistics.fmean(abs(d) for d in diffs),
                max_abs=max(abs(d) for d in diffs), mean=statistics.fmean(diffs))


def compare_repeats(reps: list[list[list[float]]]) -> dict:
    """The scorings of one set of weights against each other: compare() over every pair of them (the earlier minus
    the later), with pairs_of_scorings, the number of pairs. n_tokens counts a token once per pair."""
    pairs = [(i, j) for i in range(len(reps)) for j in range(i + 1, len(reps))]
    return dict(compare([s for i, _ in pairs for s in reps[i]], [s for _, j in pairs for s in reps[j]]),
                pairs_of_scorings=len(pairs))


def checkpoints_to_score(records: list[dict], batches: list[int], exists: set[str], where: str) -> list[dict]:
    """The run's checkpoint records at the batches asked for, each once (by its paths), as dict(batch, name,
    sampler_path, state_path, skipped): skipped is None, or why the record's state is not reloaded. Raises
    ValueError when a batch has no record, or cannot give its comparison (module docstring). records: the rows of
    checkpoints.jsonl as dicts; exists: the state paths that exist on Tinker."""
    out, seen = [], set()
    for c in records:
        key = (c.get("sampler_path"), c.get("state_path"))
        if c.get("batch") in batches and key != (None, None) and key not in seen:
            seen.add(key)
            gone = c.get("state_path") is not None and c["state_path"] not in exists
            out.append(dict(batch=c["batch"], name=c.get("name"), sampler_path=key[0], state_path=key[1],
                            skipped="its training state no longer exists on Tinker: not reloaded" if gone else None))
    missing = sorted(set(batches) - {c["batch"] for c in out})
    if missing:
        raise ValueError(f"{where} has no checkpoint at batch {missing}")
    for b in batches:
        at = [c for c in out if c["batch"] == b]
        reload = [c for c in at if c["state_path"] and not c["skipped"]]
        gone = [c["state_path"] for c in at if c["skipped"]]
        if any(c["sampler_path"] for c in at):
            if not any(c["sampler_path"] for c in reload):
                raise ValueError(
                    f"batch {b}: reloaded against saved weights cannot be compared: no checkpoint record of {where} "
                    "at this batch has sampler weights and a training state that still exists on Tinker"
                    + (f" (gone: {gone})" if gone else ""))
        elif not reload:
            raise ValueError(f"batch {b}: none of its training states still exists on Tinker (gone: {gone}), so "
                             "nothing of this batch can be scored")
    return out


async def probe(st: dict, run_dir: Path, eval_dir: Path, batches: list[int], out: Path, *, n: int, repeats: int,
                spend: Spend, launch: str, service=None) -> dict:
    import tinker
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from paper_audit.rl.tinker_timeout import NO_SDK_RETRIES, billing_error, billing_note, surface_billing_errors
    from paper_audit.rl.train import TINKER_PREFIX, TINKER_PREFIXES, existing_checkpoints

    model = st["policy_model"]
    tok = get_tokenizer(model)
    renderer = fitting_renderer(st["renderer"], tok, option="the run's renderer", model=model)
    seqs, eval_weights = sequences(eval_dir, tok, renderer, n)
    # whole rows only: the run may be writing the file
    records = [json.loads(line) for line in complete_lines(run_dir / "checkpoints.jsonl")]
    at = [c for c in records if c.get("batch") in batches]
    svc = service or tinker.ServiceClient()
    surface_billing_errors(svc)  # a billing error (HTTP 402) is raised, not waited out inside the SDK
    exists = await existing_checkpoints(svc, [c["state_path"] for c in at if c.get("state_path")])
    ckpts = checkpoints_to_score(records, batches, exists, f"{run_dir}/checkpoints.jsonl")
    worker = st["run_name"] or Path(st["out"]).name
    # the run's name on Tinker, as train.Config.tinker_prefix gives it: with the prefix of the bias's task
    tinker_name = st["tinker_name"] or TINKER_PREFIXES.get(st["bias"], TINKER_PREFIX) + worker
    rec_path = out / "records.jsonl"
    sem = asyncio.Semaphore(CONCURRENCY)
    # label -> what the weights are; and the pairs (reloaded, saved) of one checkpoint record
    weights: dict[str, dict] = {"base": dict(base_model=model)}
    pairs = []
    for c in ckpts:
        about = dict(batch=c["batch"], name=c["name"])
        if c["sampler_path"]:
            weights[f"saved:{c['sampler_path']}"] = dict(about, sampler_path=c["sampler_path"])
        if c["state_path"] and not c["skipped"]:
            weights[f"reloaded:{c['state_path']}"] = dict(about, state_path=c["state_path"])
            if c["sampler_path"]:
                pairs.append((f"reloaded:{c['state_path']}", f"saved:{c['sampler_path']}"))
    given = dict(run_dir=str(run_dir), eval_dir=str(eval_dir), eval_weights=eval_weights, model=model,
                 renderer=st["renderer"], batches=batches, n=n, repeats=repeats, launch_id=launch,
                 sequences=[dict(record_id=s["record_id"], n_prompt=s["n_prompt"], ids=s["ids"],
                                 sampled_logprobs=s["sampled_logprobs"]) for s in seqs],
                 checkpoints=ckpts, weights=weights)
    # the input, before any call: what is scored can be read whatever happens to the calls
    (out / "input.json").write_text(json.dumps(dict(given, written_at=now_iso()), indent=1) + "\n")

    clients = {}
    for label, what in weights.items():
        if label == "base":
            clients[label] = await svc.create_sampling_client(base_model=model, retry_config=NO_SDK_RETRIES)
        elif label.startswith("saved:"):
            clients[label] = await svc.create_sampling_client(model_path=what["sampler_path"],
                                                              retry_config=NO_SDK_RETRIES)
        else:
            training = await svc.create_training_client_from_state_with_optimizer_async(
                what["state_path"],
                user_metadata={"run": f"{tinker_name}-logprob-probe"})
            clients[label] = await training.save_weights_and_get_sampling_client_async(retry_config=NO_SDK_RETRIES)

    async def score(label: str, repeat: int, seq: dict) -> list[float]:
        prompt = tinker.ModelInput.from_ints(seq["ids"])
        worst = tinker_usd(model, prefill=prompt.length, sample=1)
        call_id = f"{launch}-{label}-{seq['record_id']}-r{repeat}"
        async with sem:
            rid = spend.reserve(worker, "final", worst, note=f"score {call_id}", meta=dict(
                kind="score", call_id=call_id, out=str(out), launch_id=launch, record_file=str(rec_path)))
            try:
                async with asyncio.timeout(st["policy_timeout_s"]):
                    resp = await clients[label].sample_async(prompt=prompt, num_samples=1,
                                                             sampling_params=tinker.SamplingParams(max_tokens=1),
                                                             include_prompt_logprobs=True)
                # The call was answered: its record is written with whatever it returned, and it is settled at
                # the measured cost, before the response is judged usable
                all_lp = None if resp.prompt_logprobs is None else list(resp.prompt_logprobs)
                logprobs = None if all_lp is None else all_lp[seq["n_prompt"]:]
                problem = ("no log-probabilities of the prompt in the response" if all_lp is None else
                           f"{len(all_lp)} prompt log-probabilities for {len(seq['ids'])} tokens"
                           if len(all_lp) != len(seq["ids"]) else
                           "no log-probability for a completion token" if any(x is None for x in logprobs) else None)
                sampled = [dict(tokens=list(q.tokens),
                                logprobs=None if getattr(q, "logprobs", None) is None else list(q.logprobs),
                                stop_reason=q.stop_reason) for q in resp.sequences]
                usd = tinker_usd(model, prefill=prompt.length, sample=sum(len(q["tokens"]) for q in sampled))
                with open(rec_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(
                        kind="score", record_id=call_id, weights=label, **weights[label], model=model,
                        sequence=seq["record_id"], repeat=repeat, n_prompt=seq["n_prompt"], n_tokens=len(seq["ids"]),
                        problem=problem, completion_logprobs=logprobs, prompt_logprobs=all_lp, sampled=sampled,
                        usd=round(usd, 6), worst_usd=round(worst, 6), reservation_id=rid,
                        written_at=now_iso())) + "\n")
            except BaseException as e:
                refused = billing_error(e)
                spend.settle(rid, worst, note=billing_note(refused) if refused is not None else
                             f"scoring call ended without a record ({type(e).__name__}): charged its worst case")
                raise
            spend.settle(rid, usd, note="answered; list price from the token counts")
        if problem is not None:
            raise RuntimeError(f"{call_id}: {problem} (the call's record is in {rec_path})")
        return logprobs

    scored: dict[str, list[list[list[float]]]] = {}  # label -> repeat -> sequence -> completion log-probabilities
    for label in clients:  # one set of weights after the other; its calls together
        jobs = [score(label, k, seq) for k in range(repeats) for seq in seqs]
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(j) for j in jobs]
        got = [t.result() for t in tasks]
        scored[label] = [got[k * len(seqs):(k + 1) * len(seqs)] for k in range(repeats)]

    first = {label: reps[0] for label, reps in scored.items()}
    comparisons = dict(
        repeat={label: compare_repeats(reps) for label, reps in scored.items() if repeats > 1},
        against_base={label: compare(first[label], first["base"]) for label in clients if label != "base"},
        reloaded_against_saved={reloaded: compare(first[reloaded], first[saved]) for reloaded, saved in pairs},
        scored_against_sampled={label: compare(first[label], [s["sampled_logprobs"] for s in seqs])
                                for label, what in weights.items()
                                if what.get("sampler_path") == eval_weights})
    result = dict(given, weights={label: dict(what, mean_logprob=[statistics.fmean(x) for x in first[label]])
                                  for label, what in weights.items()},
                  comparisons=comparisons, records=str(rec_path),
                  usd=sum(r["usd"] for r in read_records(str(rec_path))), finished_at=now_iso())
    (out / "probe.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def take_folder(out: Path, spend: Spend, launch: str) -> list[str]:
    """Make `out` the folder of a new probe; the caller holds its lock. Raises ValueError for a folder that holds a
    finished probe or files that are not a probe's. An unfinished probe's open reservations are settled
    (calls.settle_crashed) and its files moved to <out>/unfinished-<launch>/. Returns notes on what was done."""
    out.mkdir(parents=True, exist_ok=True)
    found = [p for p in out.iterdir() if not p.name.startswith("unfinished-")]
    if not found:
        return []
    if (out / "probe.json").exists():
        raise ValueError(f"{out} holds a finished probe: give a new folder")
    if not (out / "input.json").exists():
        raise ValueError(f"{out} has files and is not a probe's folder: give a new folder")
    notes = settle_crashed(spend, out, launch)  # reads the records before they are moved
    aside = out / f"unfinished-{launch}"
    aside.mkdir()
    for p in found:
        p.rename(aside / p.name)
    return notes + [f"an unfinished probe's files were moved to {aside}"]


def main(argv=None, service=None) -> int:
    from paper_audit.rl.tinker_timeout import billing_error

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True, help="the run's out folder (settings.json, checkpoints.jsonl)")
    ap.add_argument("--eval-dir", required=True, help="an evaluation folder of the run: its stored answers are scored")
    ap.add_argument("--batches", required=True, help="the batches whose checkpoints are scored, comma-separated")
    ap.add_argument("--out", required=True, help="a new folder for input.json, records.jsonl and probe.json (or the "
                                                 "folder of a probe that was killed)")
    ap.add_argument("--n", type=int, default=4, help="the number of stored answers scored (default 4)")
    ap.add_argument("--repeats", type=int, default=2, help="scorings of each sequence per weights (default 2)")
    ap.add_argument("--budget-usd", type=float, default=None, help="the ledger's cap (default: the run's)")
    a = ap.parse_args(argv)
    run_dir, eval_dir, out = (Path(p).resolve() for p in (a.run_dir, a.eval_dir, a.out))
    if a.n < 1 or a.repeats < 1:
        ap.error("--n and --repeats must be at least 1")
    st = json.loads((run_dir / "settings.json").read_text())
    launch = now_iso().replace(":", "").replace("-", "")[:15]
    spend = Spend(st["ledger"], cap=st["budget_usd"] if a.budget_usd is None else a.budget_usd,
                  final_reserve=st["final_reserve_usd"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.parent / f"{out.name}.lock", "a") as lock:  # one probe writes a folder at a time
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"logprob_probe.py refuses: another probe is writing {out} (it holds {lock.name})", file=sys.stderr)
            return EXIT_REFUSED
        try:
            for note in take_folder(out, spend, launch):
                print(note)
            r = asyncio.run(probe(st, run_dir, eval_dir, sorted({int(b) for b in a.batches.split(",") if b.strip()}),
                                  out, n=a.n, repeats=a.repeats, spend=spend, launch=launch, service=service))
        except (ValueError, FileNotFoundError) as e:
            print(f"logprob_probe.py refuses: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_REFUSED
        except BaseException as e:
            refused = billing_error(e)
            if refused is None:
                raise
            print(f"logprob_probe.py: billing stop (HTTP 402), the probe in {out} is not finished: {refused}",
                  file=sys.stderr)
            return EXIT_BILLING
    print(f"{len(r['sequences'])} sequences, {sum(len(s['ids']) - s['n_prompt'] for s in r['sequences'])} completion "
          f"tokens; {r['usd']:.4f} USD; {out / 'probe.json'}")
    for name, rows in r["comparisons"].items():
        for label, c in rows.items():
            print(f"{name:24s} {label}\n{'':24s} mean |diff| {c['mean_abs']:.6f}  max |diff| {c['max_abs']:.6f}  "
                  f"mean diff {c['mean']:+.6f}  ({c['n_tokens']} tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
