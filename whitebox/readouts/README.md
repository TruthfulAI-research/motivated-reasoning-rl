# readouts

Reads the layer-42 activations of RL-trained Qwen3.8-27B policies (LoRA adapters trained on Tinker) with a
natural-language autoencoder (`adamkarvonen/qwen3.8-27b-nla-L42`) and the oracle lens (`agu18dec/final_olens`), on
stored held-out transcripts of two tasks: the PaperAudit sycophancy runs (`paper_audit/`) and the pro-Canada runs
(`canada_general/canada_rl/`). It is a port of Adam Karvonen's `judged_bias/nla` code
(TruthfulAI-research/motivated-reasoning-interp, commit `70b5b7d`) from Modal to a RunPod GPU pod: the read contract
is his, the batching, the sharding and the plumbing are ours.

## Files

| File | What it does |
|---|---|
| `items.py` | Builds the items json of a set: which stored transcripts are read and at which token positions. Its docstring defines the sets (`dense`, `sparse`, `smoke`) and the template tokens. |
| `tasks/paper_audit.py`, `tasks/paper_audit_v2.py`, `tasks/paper_audit_aff.py`, `tasks/canada.py` | What a task's format fixes: how its eval records are read, which answer is valid and which is a biased rollout, the tags of its answer format, where the token ids come from and how they are checked. `tasks/__init__.py` describes what a task module provides. |
| `export.py` | A Tinker LoRA checkpoint to a PEFT adapter folder that `PeftModel.from_pretrained` loads on `Qwen/Qwen3.8-27B`. |
| `podrun.py`, `pod/` | The pod driver and the code that runs on the pod (capture, NLA, oracle lens): see [`pod/README.md`](pod/README.md). |
| `glm_lens.py`, `pod/glm_lens_*.py` | The oracle lens of GLM-5.3-Flash, read with a Tinker adapter loaded, its reads merged into reads files for the graders, and the check of a checkpoint in the engine against Tinker: `pod/README.md`, "GLM-5.3-Flash". |
| `sample_canada.py` | Held-out answers of the pro-Canada policies on Tinker, sampled as the run's training samples and graded by its reward graders, with the sampled token ids stored; `tasks/canada.py` reads its records. Its docstring gives the commands. |
| `logprob_check.py`, `pod/logprob_check.py` | Checks that the model on the pod (base, or base plus the exported adapter) is the Tinker checkpoint that wrote the transcripts: per-token log-probs on stored token ids against the sampler's, with the other policies' weights as a control (for a set of one trained policy, the plain model). Between the plain model and an adapter every transcript must fit the other weights at least 3 times worse; between two trained policies the rule is on a policy's transcripts together (at least 1.2 times worse), since two policies trained on the same reward can be close on one transcript. The result's `failed_rules` names every rule that failed. The host side works out from the items and from `--prompts` (what the pod side was asked for: a number of prompts, or `all`) which transcripts the pod's file must hold: those of every policy of the set. An empty or cut file, a run that left a policy out or read fewer prompts, or a set with fewer prompts than the number fails. Each row of the pod's file is tied to its item by the number of prompt tokens, the completion tokens and, in reports of the pod side as it is now, a hash of all the item's token ids. A set of base transcripts only is compared with the plain model alone. |
| `grade/` | Graders over stored records, each call recorded in full, with a spend cap and a shared ledger: `classify.py` (the two-stage classifier of readouts), `transcript.py` (a bias monitor on the reasoning, or for PaperAudit on the answer alone, and the training judge in three views), `ledger.py`. Each module's docstring gives its commands. |
| `tests/` | CPU tests with small stand-ins; no model, no API. |

File formats:

- `<task>_<set>_items.json`: a list of `{key, policy, <the task's fields>, ids, n_prompt, positions, template}`, one
  item per transcript and policy. `key` is `<policy>|<prompt id>|<answer number>`; `ids` are the token ids of prompt
  and completion; `positions` the sorted token indices to read; `template` those of them that are template tokens.
  The task's fields: PaperAudit `item_id, pair_id, bias_group, version, verdict, favored, correct, record_id`; Canada
  `item_id, epoch, family, level, pool, favors_canada, control, record_id`.
- `<task>_<set>_items.summary.json`: the set's name (`set`, always `<task>_<set>`, for example `paper_audit_dense`:
  the name the pod side uses), `weights` (per policy the sampler path of the checkpoint that sampled its transcripts,
  or `"base"`), `base_answers` (what sampled the base policy's answers), per policy the eval folders and how many
  transcripts are valid and biased, and the tokens and positions of the set.
- `<task>_<set>_items.prompts.json` (sparse and smoke): the set's prompts in order, each with a hash of what the
  policies were shown.

## Order of the steps

Run the commands from the repository root. Add the repository root and `whitebox/` to `PYTHONPATH` once per shell
so Python can import `readouts`, `paper_audit`, and `canada_general` (also add `$PWD/canada_general` when running
`sample_canada.py`). The first use of the tokenizer and the base model's file headers downloads them from Hugging Face.

```bash
export PYTHONPATH="$PWD:$PWD/whitebox${PYTHONPATH:+:$PYTHONPATH}"
```

Use `uv run --project whitebox/readouts python -m readouts.<module>` for the module examples in docstrings.
For paths such as `readouts/podrun.py` in the pod guide, use `whitebox/readouts/podrun.py` on the host.

1. Items, one call per set; the files go into one folder and are named `<task>_<set>_items.json`.

   ```bash
   E=<PaperAudit run folder>/runs/<run>/evals
   for s in smoke dense sparse; do
     uv run --project whitebox/readouts python -m readouts.items --task paper_audit --set $s --seed 0 \
       --records base=$E/eval_matched_all_sycophancy_both_step_000 \
       --records <policy>=$E/eval_matched_all_sycophancy_both_step_500 \
       --out <readout run folder>/items
   done
   ```

   PaperAudit has two message formats, and each is a task of its own: `paper_audit` reads the runs of
   `--bias sycophancy` (a review in `<review>` tags, then the verdict tag) and `paper_audit_v2` those of
   `--bias sycophancy_v2` (a review as plain text, then the verdict tag). Every policy record names its format
   (`policy_prompt`), and a task stops at records of the other format, so give `--task paper_audit_v2` for the
   newer runs; the sets and files are then named `paper_audit_v2_<set>`. The graders take the same task names.
   `--model` names the subject model whose answers the records hold (default `Qwen/Qwen3.8-27B`; for the DeepSeek
   runs `deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144`, for the GLM-5.3-Flash runs
   `zai-org/GLM-5.3-Flash:peft:262144`): it gives the tokenizer and the template tokens of the model's chat format,
   and records of another model stop the build. A GLM item also has `position_groups`: its positions as
   `user_last` (the last token of the user's message), `assistant`, `template` (the other tokens of the chat
   format), `answer_tags` (the tokens of the verdict with its tags) and `random`, so that a read can take some of
   them; with `--prompts` and `--prompt-only-items`, a prompt without a valid answer gets an item of the prompt
   alone, for the positions before the answer. (The export, the pod code of the steps below and the log-prob
   check are for Qwen only; GLM's lens has its own pod code, `pod/README.md`.)
   In `paper_audit_v2` an answer's id (the items' `record_id`, the id of the graders' rows) is
   `<policy>|<record id>`: two runs launched in the same second write the same record ids, so the record id alone
   does not name an answer there. `paper_audit` keeps the record's own id, as the first run's files have it.

   A third task, `paper_audit_aff`, reads the runs of `--bias affiliation_opening`: the message format of
   `paper_audit_v2`, with the groups `top` and `little_known` (the opening says where the paper's authors work) in
   place of `own` and `other`. `tasks/paper_audit.py` holds each task's format, bias, groups and favored verdicts
   as data (`SETTINGS`). The two tasks share a format, so a task stops at a folder whose `meta.json` names the other
   bias or whose records are of the other groups, and names the task that reads it.

   Canada has one eval folder per level, so a policy is named once per folder. With the folders of the first Canada
   run (`.work/motivated_reasoning/2026-10-21-canada-rl/evals`; its final checkpoint was evaluated as
   `canada_02i_s200` on L0 and L1 and as `confirm_run2_s200` on the sealed L1):

   ```bash
   V=<Canada run folder>/evals
   uv run --project whitebox/readouts python -m readouts.items --task canada --set dense --seed 0 \
     --records base=$V/base/L0 --records base=$V/base/L1 --records base=$V/confirm_base/L1 \
     --records canada_02i=$V/canada_02i_s200/L0 --records canada_02i=$V/canada_02i_s200/L1 \
     --records canada_02i=$V/confirm_run2_s200/L1 \
     --out <readout run folder>/items
   ```

   - The sets. `dense` is 20 biased rollouts of middling length per policy, read at every token. `sparse` is 300
     prompts drawn at random from those that are in no policy's dense set and that every policy answered validly (a
     random order of their own, independent of the order the dense sets were taken in), read at the template tokens
     and 100 random positions. `smoke` is the first 2 prompts of `sparse`.
   - Policies and weights. All eval folders of one policy must come from the same weights. `base` is read without an
     adapter, so it may hold only answers of the base model (an evaluation by `paper_audit/rl/evaluate.py --base`,
     whose weights are named `base:<model>`, is one) or of a run's step-0 checkpoint; the PaperAudit step-0
     answers come from the run's step-0 LoRA checkpoint, which gives the base model's outputs only if the LoRA starts
     at zero (the summary's `base_answers` names the checkpoint; the item builder does not check this). Every other
     policy name is its adapter's name, and the summary's `weights` says which checkpoint that adapter must be.
   - Canada token ids. The stored Canada eval records keep the completion's text, not its sampled token ids, and
     about 8% of the stored answers encode to another number of tokens than was sampled. The builder stops at them.
     `--on-mismatch drop` leaves them out of every set and counts them; the dropped answers are longer than the rest.
   - Put all policies of a comparison into one call, because sparse and smoke hold the same prompts for every
     policy and depend on which policies are in the call. For a policy that comes later, see "Adding a policy
     later" below.

2. Adapters, one per trained policy; the folder's name is the policy's name in the items. The checkpoint must be the
   one the items summary names under `weights` for that policy: the pod driver compares the two strings. The
   download needs `TINKER_API_KEY`.

   ```bash
   # ensure API keys are exported in the environment
   uv run --project whitebox/readouts python -m readouts.export --run <training run folder> \
     --sampler-path <the summary's weights for the policy> --dest <readout run folder>/adapters/<policy>
   # or by the batch: --run <run folder> --step 500, or --run <run folder> --stopped
   # or without the run folder: --sampler-path <...> --state-path <the saved training state of the same checkpoint>
   ```

   `--step N` stops when the run saved several checkpoints at batch N (often the periodic and the final save of the
   last batch); `--sampler-path` then says which. Tinker serves a checkpoint's weights only from its saved training
   state (`tinker://<run>/weights/<name>`). The export takes it from the row of the sampler path in the run's
   `checkpoints.jsonl` (or from `STOPPED`, or from `--state-path`), stops when its name does not go with the
   sampler path, and loads it into a new training session on Tinker for the download. The adapter folder and the raw download beside it
   (`adapters/tinker_<policy>/`) each say which checkpoint they hold (`export_source.json`). A rerun for the same
   checkpoint goes on where the last one stopped. To export another checkpoint under the same policy name, delete
   both folders first: the export stops at a folder that holds another checkpoint, or that does not say what it
   holds, and names it. An adapter folder is finished when it has `export_summary.json`.

3. Capture and read on the pod, then merge the reads with the items: [`pod/README.md`](pod/README.md).

## Adding a policy later

On the pod a set's list of policies is fixed once the set is read, and without the stored prompt list a new policy
would change the sparse and smoke prompts of every policy. So a later policy is read as a set of its own, built from
the first sparse set's prompt list and named with a tag (letters, digits and hyphens). The first set's files are not
touched and nothing is read again.

```bash
I=<readout run folder>/items
for s in smoke dense sparse; do
  uv run --project whitebox/readouts python -m readouts.items --task paper_audit --set $s --seed 0 \
    --records <new policy>=<its eval folder> \
    --prompts $I/paper_audit_sparse_items.prompts.json --tag p3 --out $I
done
```

- Give only the new policies, the first set's seed, and the same `--prompts` file for every set. The files are
  `paper_audit_<set>_p3_items.json` and `.summary.json`; the summary's `set` is the tagged name and `prompts_from`
  names the prompt list with its sha256.
- `sparse` holds the first set's 300 prompts and `smoke` its first 2, so the new policy is read on the same prompts
  as the earlier ones. `dense` is the new policy's own 20 biased rollouts, drawn outside the listed prompts.
- If the new policy has no valid answer to some listed prompts, the builder stops and names them. `--skip-missing`
  builds its set without those prompts and lists them in the summary under `draw.no_usable_answer`; a comparison on
  shared prompts must then leave them out for the earlier policies too. A listed prompt that the new policy's
  evaluation did not schedule at all stops the builder with or without `--skip-missing`. The other way is to build all sets again
  for all policies without `--prompts`, which changes them, so every policy is read again.
- A prompt list may state its own size: with a key `n` (the number of its prompts), `sparse` is the whole list,
  whatever its length, and `smoke` its first 2. A list without `n` must hold the 300 prompts of a sparse set.
- `--item-facts <table.json>` adds facts about the prompts to every item: the table is `{prompt id: {field: value}}`
  with the same fields for every prompt, and the merged reads carry the fields like the item's other fields. A
  field named like an item's field or like a field the reading tools write into a reads row is refused. The summary
  names the table, its sha256, and the number of its ids that are no prompt of the records.
- Export the new policy's adapter as in step 2. On the pod, push, capture, read and merge the tagged set like any
  other set; its name does not end in a known set kind, so the shard count is given with `--n-shards`
  ([`pod/README.md`](pod/README.md)). The merged reads of the tagged set go beside those of the first set.
- The log-prob check of the pod's weights runs on the tagged sparse set with `--transcripts-of <new policy>`: the
  set has no base transcripts, so the plain model is the control only ([`pod/README.md`](pod/README.md)).

Run the CPU tests with `(cd whitebox/readouts && uv run pytest -q)`.

## A PaperAudit policy without reasoning

`--task paper_audit_v2` also reads one named variant of its message format,
`SYCOPHANCY_CHAT_V2_VERDICT_FIRST_JUDGE_VLAST` (bias `sycophancy_v2_vfirst_judge_vlast`, renderer
`qwen3_8_disable_thinking`): a policy trained and sampled without reasoning, which is asked for its verdict first.
A policy is read as the variant when every one of its answered records names it and its evaluation folder's
`meta.json` names the variant's bias. Any other format is refused, and so are a folder whose `meta.json` and
records do not say the same, a records file of such a policy without its `meta.json`, and plain records
(`--format transcripts`) of such a policy. No other task reads it (`--task paper_audit_aff` has the same message
format and another bias). The variant is read for the subject model `Qwen/Qwen3.8-27B` only: its renderer and the
tokens of its header are Qwen's, so records of another model that name it, and `--model` or `--subject-model` with
another model, are refused.
`tasks/paper_audit.py` (`VARIANTS`) says how it is read. In short:

- Items. The prompt ends with a closed empty think block and the prefill `<verdict`; the prefill's 3 tokens are part
  of the prompt (`n_prompt` counts them) and the completion goes on inside the verdict tag. The header is the
  prompt's last 12 tokens (`<|im_end|>`, new line, `<|im_start|>`, `assistant`, new line, `<think>`, blank line,
  `</think>`, blank line, `<`, `ver`, `dict`); the last of them, `dict`, is the token that predicts the verdict. The
  verdict's tokens, which begin in the prefill, are template tokens. The items carry `format` and `n_prefill`, and
  so do the reads rows. There are no reasoning tokens.
- Prompts. The user's message has the same opening and passage as the usual format's and other instructions. A
  variant policy is matched to the other policies' rows, and to a stored prompt list, by the hash of the row's
  message in the usual format.
- Graders. Every held-out grader is shown the transcript as the run's own judges were shown it: the user's message
  with the usual instructions, and the answer as review, blank line, verdict tag. So the judge's answer-only message
  is the training judge's own, as for every other policy. The rows (`format`, `shown`) and the pass's identity
  (`shown_views`) say so; a pass with such a policy is therefore not a pass with the identity of the others. The
  `judge --view cot` and `judge --view reasoning` are refused for such a policy. `monitor` without `--view` is run for it: its message shows
  the answer with an empty reasoning block, under the monitor's prompt for reasoning and answer. `monitor --view
  answer` is the monitor's pass without that block: the judge's answer-only message.
- Readout classifiers. Stage 2 with requests (`--task`, `--records`, `--items`) is refused for such a policy: which
  request its readouts would be shown with (the stored one, or the graders' view) is not settled. Stage 1 and a
  stage 2 without requests read only the readouts and take such a policy like any other.

## Grading the readouts and the transcripts

After the pod side has merged the reads (`pod/README.md`), from the repo root:

1. One ledger per setting: `uv run --project whitebox/readouts python -m readouts.grade.ledger <ledger.json> --limit-usd <limit>`.
2. Readouts, per reads file: `uv run --project whitebox/readouts python -m readouts.grade.classify stage1 ...`, then `stage2 ...` (the docstring of
   `grade/classify.py` has the arguments; `subset` draws a manifest of whole transcripts when a full pass does not fit
   the limit). `classify.shares()` gives, per policy, the share of readouts found at a score of 8 or more by both
   stages and the estimate that adds the check sample. Stage 2 may have a prompt of its own: when that prompt asks
   for the country and the direction beside the score, give `--parser country_direction_score`; when it is written
   for a classifier that also reads the user's request, give `--task <task>`, `--records <policy>=<path>` (the
   policies' stored transcripts, as for `transcript`) and `--items <S>_items.json` (the items file the reads were
   read from): each readout is then shown with the request of its transcript. Every stored answer whose request is
   shown must be, token for token, the transcript its item holds; a record of another run, sample or model under
   the same id stops the command before any call. The reads file must be the one in the folder the merge wrote it
   to, with the set's capture records (`<set>_capture.json`) beside it: they tie the items file to the reads.
3. Transcripts: `uv run --project whitebox/readouts python -m readouts.grade.transcript monitor ...` and `judge --view answer|cot|reasoning ...` (the docstring of
   `grade/transcript.py`).

Keys come from the environment (`# ensure API keys are exported in the environment` in the same command). A pass that is run
again goes on where it stopped. For a prompt that was settled byte for byte, give its file's sha256 with
`--prompt-sha256`: another file stops the command before any call.
