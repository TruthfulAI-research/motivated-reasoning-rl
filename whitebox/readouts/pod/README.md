# The pod side of the readouts

These scripts run on a RunPod GPU pod. They capture the layer-42 activations of Qwen3.8-27B policies at the items'
token positions and read every activation with two tools: the Qwen3.8 NLA (a natural-language autoencoder) and the
oracle lens. `../podrun.py` drives the pod from the host machine and merges the results. The oracle lens of
GLM-5.3-Flash is read by other code in this folder, with its own steps: see "GLM-5.3-Flash: the oracle lens with a
Tinker adapter loaded" below.

The code is a port of Adam Karvonen's Modal code (TruthfulAI-research/motivated-reasoning-interp, commit 70b5b7d,
`judged_bias/nla/modal_app.py` and `olens_app.py`). The read contract is his, unchanged; the docstring of each module
lists what is his and what is ours.

| What | Value |
|---|---|
| Activation | output of decoder block 42 of `Qwen/Qwen3.8-27B` at revision `37561816` (HF `hidden_states[43]`), bf16, with the policy's PEFT adapter, or none for the policy `base` |
| NLA | `adamkarvonen/qwen3.8-27b-nla-L42` at `3eed75e5`: its AV adapter on the `av_base` of `ceselder/qwen3.6-27b-nla-rl` at `5a13b7ec`, EasyNLA's prompt and injection hook at commit `5341921`; temperature 1, top_p 1, top_k 0, up to 256 new tokens, one explanation per activation; `mse` is the AR's error on sqrt(d)-normalized vectors |
| Oracle lens | `agu18dec/final_olens`, `lens_rl_step300`, revision `e1b1f4dc`, loaded with the release's `olens.py` on Qwen3.6-27B; temperature 1, top_p 1, top_k 0, up to 128 new tokens, the template ban, no stop before 24 tokens; `cos`, `cos_shuf` and `cos_mean` from the lens's AR |
| Rows | every (transcript, position) of every policy, shuffled with seed 0, shard k of n = rows[k::n]; a lens shard holds the same rows as the NLA shard of that number |
| Sampling seed | ours: a hash of the tool, the set, the shard and the rows the shard file already has, recorded per run of a shard. Adam's NLA sets none and his lens uses 1000 * shard + rows written |

Adam's code loads the newest revision of the first three repositories; here they are pinned to the revisions of
2026-11-14, and a command stops when a loaded folder is not the pinned one.

## Files

| File | What it does |
|---|---|
| `readout_pod.py` | The commands: `download`, `capture`, `nla`, `olens`, `nla-selftest`, `olens-selftest`. With `--gpus` it starts one process per GPU. |
| `capture.py` | `capture`: one forward pass per item, the activations and the sum of the normalized vectors; checks its environment, the items, and that the adapter's LoRA weights are attached and loaded. |
| `nla_read.py` | `nla` and its self-test. |
| `olens_read.py` | `olens` and its self-test. |
| `shards.py` | The file layout, the fingerprints of a capture's inputs, the row order and shards, resuming a shard file, the fan-out over GPUs. |
| `setup.sh` | The two environments (`/root/venv-nla`, `/root/venv-olens`) and the model downloads. |
| `requirements-<env>.in`, `.txt` | Adam's pins, and the full lock made from them: `uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_28 requirements-<env>.in -o requirements-<env>.txt`. |

## Names

- A set is named `<task>_<set>`, for example `paper_audit_dense` or `canada_sparse`. Activations and results are
  stored by set name, so the task in the name keeps the two tasks' files apart. Its items file is
  `<task>_<set>_items.json`, with `<task>_<set>_items.summary.json` beside it (`../items.py` writes both).
- The shard count defaults to Adam's for the kind of set the name ends with: `_smoke` 1, `_dense` 16, `_sparse` 24. A
  name that ends otherwise, such as a later policy's set `<task>_sparse_p3` or a replicate `<task>_dense_r2`, needs
  `--n-shards`. The count need not equal the
  number of GPUs: GPU i takes the shards k with k mod (GPUs) = i.
- A policy is `base` or the name of an adapter. `base` is captured without an adapter, and only `base` is.

## What the pod needs

These numbers are estimates from the sizes of the model files (bf16), not measurements.

- **GPU memory.** `capture`: about 56 GB (Qwen3.8-27B), so an 80 GB GPU is enough. `nla`: the AV (about 55 GB) and
  the AR (about 35 GB) are on one GPU, about 90 GB before the batch. `olens`: the lens and its AR are two copies of
  Qwen3.6-27B on one GPU, about 111 GB before the batch. Both tools therefore need a GPU with more than 80 GB: Adam
  ran them on an H200 (141 GB) with batches of 256, which is the default here (`--batch`). A batch that does not fit
  ends the process with an out-of-memory error; start it again with a smaller `--batch`, and it goes on where the
  shard file ends.
- **NVIDIA driver 580 or newer.** The NLA environment's torch (2.14.1 from PyPI) is built for CUDA 13.0. `up` reads
  the pod's driver version and stops before anything is installed when it is older.
- **Disk.** The models take about 205 GB: Qwen3.8-27B 56, Qwen3.6-27B 56, av_base 55, the NLA release 37, the lens
  files 1. With the two environments, the container disk needs about 250 GB; `podrun.py up` asks for 320 GB and
  puts the models in `/root/hf` (`--container-disk`, `--hf-home`). `/workspace` holds only inputs, outputs and logs:
  an activation takes 10 kB, so a million positions take 10 GB.
- **Image.** One with `uv`, `git` and a kill timer: the armed steering-vectors pod image (`POD_IMAGE`). `up` stops
  when the new pod has no kill-timer deadline (`/root/kill_timer.deadline`), since such a pod bills until `down`;
  release it with `down --skip-fetch`. `up --no-kill-timer` goes on, for an image that has none. `timer` checks
  more: it exits 1 unless the deadline is in the future by the pod's clock (with `--at-most <hours>`, at most that
  far) and the timer's process runs.
- **Kill timer.** `up --kill-after <hours>` has no default: the pod deletes itself that long after its start,
  whatever runs on it. For the smoke set and one timed shard, 6 hours is enough. For a full set, take the hours that
  the measured rate gives (see "How long it takes") times 1.5. The deadline can be moved while the pod runs:
  `$P job rearm -- /usr/local/bin/kill_timer.sh arm <seconds from now>` (the armed image's script), then `$P status`
  shows the new deadline.

## Order of the steps

On the host machine, from the repository root. `R` is the run folder; `$R/PODCTL` holds the path of a frozen
steering-vectors checkout (its `pod/ops/README.md` says how to make one), and `$R/state/pod_env.sh` sets what
`podrun.py` and `podctl.py` need: the keys (`# ensure API keys are exported in the environment`), `POD_SSH_KEY`,
`POD_SSH_PUBKEY`, `POD_IMAGE` and `POD_OPS_DIR`. `keep` runs detached for as long as the pod lives: start it from a
checkout that stays, not from a session worktree that may be removed.

```bash
source $R/state/pod_env.sh
P="python3 readouts/podrun.py --run $R"
NLA=/root/venv-nla/bin/python; LENS=/root/venv-olens/bin/python; CODE=/workspace/code   # paths on the pod
T=paper_audit                                                                         # the task
POLICIES=base,<policy>                                                                 # the same list in every step

# 1. The pod. Writes $R/state/johannes-readouts.json and the pod's id to $R/RUN_LOG.md, and stops when the pod has
#    no usable NVIDIA driver.
$P up --gpus 4 --assume-cost <USD per hour for the whole pod> --kill-after <hours>
nohup $P keep --pod <pod id> >> $R/state/keep.out 2>&1 &

# 2. Code, items and adapters. One --adapter for every policy but base; the policy's name is the adapter's name.
$P push --set ${T}_smoke --items <folder>/${T}_smoke_items.json --adapter <policy>=<PEFT adapter dir>

# 3. The environments and the models (the two jobs run at the same time). Writes out/setup/.
$P job setup_nla -- bash $CODE/setup.sh nla
$P job setup_olens -- bash $CODE/setup.sh olens
$P wait setup_nla setup_olens

# 4. The smoke set: capture, the two self-tests (each on a GPU of its own), then one tool after the other.
$P job capture_smoke -- $NLA $CODE/readout_pod.py capture --set ${T}_smoke --policies $POLICIES --gpus all
$P wait capture_smoke
$P job nla_selftest -- CUDA_VISIBLE_DEVICES=0 $NLA $CODE/readout_pod.py nla-selftest --set ${T}_smoke --policies $POLICIES
$P job olens_selftest -- CUDA_VISIBLE_DEVICES=1 $LENS $CODE/readout_pod.py olens-selftest --set ${T}_smoke --policies $POLICIES
$P wait nla_selftest olens_selftest
$P job nla_smoke -- $NLA $CODE/readout_pod.py nla --set ${T}_smoke --policies $POLICIES --gpus all
$P wait nla_smoke
$P job olens_smoke -- $LENS $CODE/readout_pod.py olens --set ${T}_smoke --policies $POLICIES --gpus all
$P wait olens_smoke
$P fetch && $P merge --set ${T}_smoke --items <folder>/${T}_smoke_items.json --require-complete

# 5. A full set S (${T}_dense, ${T}_sparse): push, capture, then the two tools one after the other, or at the same
#    time on different GPUs (--gpus 0,1 for one and --gpus 2,3 for the other).
$P push --set S --items <folder>/S_items.json --adapter <policy>=<PEFT adapter dir>
$P job capture_S -- $NLA $CODE/readout_pod.py capture --set S --policies $POLICIES --gpus all
$P wait capture_S
$P job nla_S -- $NLA $CODE/readout_pod.py nla --set S --policies $POLICIES --gpus all
$P wait nla_S
$P job olens_S -- $LENS $CODE/readout_pod.py olens --set S --policies $POLICIES --gpus all
$P wait olens_S
$P fetch && $P merge --set S --items <folder>/S_items.json --require-complete

# 6. Release. `down` fetches once more, terminates the state file's pod and checks RunPod's list. The pod counts as
# released (state/<pod name>.released) only when the list was read and does not hold it; otherwise `down` exits 1
# with a WARNING in the run log and can be run again: it then only checks the list.
$P down
```

Notes on the commands:

- **Jobs.** A job's name is free; its output is in `/workspace/logs/<name>.log`, and `markers/<name>.done` or
  `.failed` appears when it ends. A `--gpus` job also writes one log per GPU (`logs/<set>_<tool>_gpu<k>.log`) or per
  policy (`logs/<set>_capture_<policy>.log`). A job whose name is still running is refused. `wait <job> ...` returns
  when the jobs ended: exit 0 when all are done, 1 when one failed (it prints the end of its log), 2 after
  `--timeout` hours (default 24), 3 when the pod stopped answering. `status` shows the markers and the last lines of
  every log.
- **The adapter check.** `push --set` reads `"weights"` in the items' summary: for every policy, the sampler path of
  the checkpoint that sampled its transcripts, or `"base"`. It stops unless `base` has the value `"base"` and no
  adapter, and every other policy comes with an adapter whose `export_summary.json` (written by `../export.py`) has
  exactly that `sampler_path`. `merge` makes the same comparison between the summary and the capture records.
- **Stored outputs are used again only for the inputs they were made from.** A capture record holds a fingerprint of
  its inputs (the policy's items: keys, token ids, positions; the adapter's files; the model revision) and the
  sha256 of the activations file written with it. Starting a command again after a failure is safe: `capture` skips
  a policy whose files exist for the same inputs, and the tools skip the rows a shard file has. With other inputs
  under the same set and policy names (items built again, a new adapter), or with an activations file that is not
  its record's, `capture`, both tools and `merge` stop and say what changed; nothing overrides this. Remove the
  set's outputs on the pod (`out/acts/<set>__*`, `out/rows/<set>.json`, `out/reads/<set>`, `out/olens_reads/<set>`)
  and run the set again, or push the changed inputs under another set name. At the next `fetch`, everything the host
  has of the old set (activations, capture records, row manifest, reads) is moved to
  `results/pod/<pod name>/superseded/` before the new files are copied.
- **A push must finish.** `push --set` writes `in/items/<set>.pushed.json` last: the items file's sha256 and each
  adapter's fingerprint. `capture` and the tools stop when it is missing or when the pod's files are not the ones it
  names; push the set again.
- **Both tools must get the same `--policies`, in the same order, and the same shard count.** The first one writes
  `out/rows/<set>.json`, which also holds the captures' fingerprints, and the other is refused if it differs.
- **`merge`.** With the default `--tool all`, both tools' reads are expected; `--tool nla` or `--tool olens` merges
  one. Without `--require-complete` a partial run is merged and what is missing is printed. With it, the command
  fails unless every tool it was asked for has every row and every policy has its capture record. It reads the pod
  folder of `--name` (`results/pod/<pod name>/out`).
- **The self-tests** read up to 8 of the smoke set's activations: of two policies (of a longer `--policies` list,
  the first two), two transcripts each, one position in the prompt and one in the response, no two the same token
  of the same prompt. `olens-selftest` is Adam's (the release's known text, Carmen at layer 40; our batched reader
  and AR against `olens.read` and `olens.ar_direction`, greedy), plus one batch through the run's own decode.
  `nla-selftest` compares our batched decode with the unbatched call of EasyNLA's `inference.py`, greedy, and the
  batched AR with the unbatched one. Each fails unless every row of the batch read its own vector (`own_vector` in
  `out/selftest/<tool>.json`): a row's batched text must share a longer start with its own unbatched text than with
  any other vector's. The texts need not be equal, because batched and unbatched bf16 arithmetic can differ in a
  late token.
- **When `own_vector` fails,** read `greedy_pairs` in `out/selftest/<tool>.json`: per vector, the batched text and
  the unbatched text, in the order of `vectors`. A mix-up shows as a batched text that equals, or nearly equals,
  the unbatched text of another vector: every row the same text, each row its neighbor's, or two rows swapped.
  Then the batching is wrong and nothing should be read. If instead every batched text starts like its own
  unbatched text and they part after a few words, while two of the unbatched texts start alike, the rule was too
  strict for these vectors: the batch is right, and the smoke reads can go on.

## When a pod dies

`keep` fetches the outputs every 5 minutes into `results/pod/<pod name>/`, a folder per pod, and ends when RunPod no
longer has the pod (its kill timer fired, or it was terminated elsewhere); it writes that to the run log. To go on,
rent a pod under another name and put the fetched outputs on it before anything runs there:

```bash
P2="python3 readouts/podrun.py --run $R --name johannes-readouts-2"
$P2 up --gpus 4 --assume-cost <USD per hour> --kill-after <hours>
$P2 push --set S --items <folder>/S_items.json --adapter <policy>=<PEFT adapter dir> --restore-from johannes-readouts
# then setup as in step 3, and the same capture, nla and olens jobs: capture finds its activations, and each shard
# file goes on where it ends. Fetch and merge with $P2.
```

`--restore-from` never replaces a file the new pod already has, and the new pod's files are fetched into its own
folder, so a shorter shard file cannot replace a longer one. It stops before copying when a fetched activations file
is not the one its capture record names.

A pod that only goes on with shards needs only that tool's environment (`setup.sh nla` or `setup.sh olens`): the
tools compare a capture's recorded model revision with the pin and do not need the subject model for it.

A fetch that was cut off when the pod died can leave these, none of which gives wrong reads:

- a capture record without its activations file: the new pod captures that policy again. Reads of the set that were
  fetched belong to the lost file, and the tools refuse them (two captures of the same inputs are not the same
  bytes);
- a shard file without its `runs.jsonl`: the tool refuses that shard; move the shard file out of the fetched folder
  before the restore, and its rows are read again;
- reads without the row manifest: the tools on the new pod write the manifest again and go on when it fits;
- a `shard_<k>.done` beside a shorter shard file: the marker is not trusted, the rows are counted.

## Adding a policy later

A set's policies are fixed when it is first read: the row manifest holds them, and both tools refuse another list.
A policy that comes later is read as a set of its own, and the earlier policies are not read again:

1. Build its items from the first set's stored prompt list with a tag (`../items.py --prompts ... --tag p3`, see
   `../README.md`). The set and its files are then named `<task>_<set>_<tag>`, for example
   `paper_audit_sparse_p3`.
2. Push, capture, read and merge that set like any other, with `--policies <the new policy>`. The name does not
   end with `_smoke`, `_dense` or `_sparse`, so give both tools the shard count: `--n-shards 24` for a sparse set,
   16 for a dense one.
3. Check the pod's weights on the tagged sparse set. It has no base transcripts, so the new policy's transcripts
   are scored under its own adapter and, as the control, under the plain model:
   `$NLA logprob_check.py --set <task>_sparse_<tag> --policies base,<the new policy> --transcripts-of <the new policy>`.
   The host side (`../logprob_check.py --prompts <the same as on the pod: a number, or all>`) then compares as
   for any other set. A set with fewer prompts than the number stops both sides. The scored policies must be all the policies of the set, on both sides.
   A tagged set of base transcripts only (the untrained model read as a set of its own) takes `--policies base`
   alone: its transcripts are scored under the plain model and no other weights, and the host side then says only
   whether they fit the plain model.

The reads of the new set have the same fields as the first set's, with one difference in meaning. The lens's
`cos_mean` is each activation's cosine with the mean unit direction of its own set, over that set's policies. For
the new set that is the new policy's activations alone, so its `cos_mean`, and an FVE computed from it, is not
comparable with the first set's. To compare, compute one mean direction from the stored activations of both sets
(`out/acts/<set>__<policy>.pt`) and each activation's cosine with it. The lens's `cos_shuf` depends on the set too:
it compares each prediction with the activation of the row before it in the batch (`olens_read.py`), and a batch is
drawn from the set's rows of all its policies. In the first set that neighbor can be another policy's activation;
in the new set it is always the new policy's own. So `cos_shuf`, and `cos` minus `cos_shuf`, are not comparable
between the two sets either. `cos` and the NLA's `mse` do not depend on the set.

## What each step writes

On the pod under `/workspace`; `fetch` copies `out/`, `logs/` and `markers/` to `$R/results/pod/<pod name>/`.

| Step | Files |
|---|---|
| `setup.sh` | `out/setup/<tool>.json` (the snapshot folders, whose names are the revisions; versions), `out/setup/venv-<env>.freeze.txt` |
| `capture` | `out/acts/<set>__<policy>.pt` = `{key: [n_positions, 5120] bf16}`; `out/acts/<set>__<policy>.capture.json` = `{policy, n, sum, seconds}` (the sum of the sqrt(d)-normalized vectors, for the predict-the-mean baseline) plus `inputs` (the fingerprint), `acts_sha256` and `acts_bytes` of the `.pt` file, `adapter` (its folder, fingerprint and `export_summary.json`), the package versions and the LoRA counts |
| `nla` | `out/reads/<set>/shard_<k>.jsonl`: one row per (key, pos_index) with `explanation`, `mse`, `response` (only when no explanation was parsed), and ours: `raw`, `raw_sha256`, `raw_len`, `hit_max_tokens` |
| `olens` | `out/olens_reads/<set>/shard_<k>.jsonl`: `explanation` (the readout), `cos`, `cos_shuf`, `cos_mean`, and ours: `explanation_sha256`, `explanation_len`, `hit_max_tokens` |
| both tools | beside each shard file, `shard_<k>.runs.jsonl` (per process that wrote rows: the prompt in full, the sampling settings, the seed, the revisions and versions, the row manifest's hash) and `shard_<k>.done`; `out/rows/<set>.json` (the row manifest) |
| self-tests | `out/selftest/nla.json`, `out/selftest/olens.json` |
| `podrun.py merge` | `$R/results/<set>_reads.jsonl` and `<set>_olens_reads.jsonl`: per row `key`, `policy`, the item's metadata fields, `position` (the token index), `region` (prompt or response), `template`, then the tool's fields; `<set>_capture.json` (the capture records, in the items' policy order); `<set>_merge.json` (the merge's receipt: the sha256 of each reads file of the set and of the capture records' file, which stage 2 with requests checks); `<set>_merge.lock` (held while a merge of the set writes) |

## How long it takes

Adam's code records no timings, so this is an estimate. His shard counts give each H200 about 4,000 rows (the
sparse set: 3 policies x 300 transcripts x about 107 positions, in 24 shards), with a limit of 12 hours per shard
and results fetched from partial runs. EasyNLA's own notes on this NLA (`experiments/qwen38_l42/BRINGUP.md`) report
about 65 generated tokens per second from Hugging Face `generate` during training. At that rate a batch of 256
explanations of up to 256 tokens takes up to 17 minutes and a shard of 4,000 rows about 4 hours; the lens, with 128
tokens, about half of that. If batched generation is much faster than in that note, a shard takes well under an
hour. The first progress lines in the logs (one every 2 batches) give the real rate: run the smoke set and one
shard before estimating the cost of a full set and choosing its kill timer. Loading the models takes a few minutes
per process, and `capture` is short next to the reads: one forward pass per transcript.

For a set with N rows per policy and P policies, the work is P x N / 4,000 of these shards per tool. `sparse` has
about 32,000 rows per policy (300 transcripts x about 107 positions); `dense` has 20 x the transcripts' token count.

## GLM-5.3-Flash: the oracle lens with a Tinker adapter loaded

For policies trained on Tinker on `zai-org/GLM-5.3-Flash`. One process holds the model on four GPUs with the lens's
adapter and the policies' adapters side by side; nothing is merged. The docstring of `glm_lens_engine.py` says how a
Tinker adapter is applied, what was checked on hardware on 2026-11-30 and what was not.

| What | Value |
|---|---|
| Subject | `zai-org/GLM-5.3-Flash` at revision `eb9eb208`, the FP8 weights as released, bf16, `device_map="auto"` |
| FP8 kernel | `kernels-community/finegrained-fp8` at commit `d46ff509`: the code of every FP8 product, which transformers loads from the Hub; the engine pins the commit |
| Lens | `agu18dec/mOre-lenses` at `5556f069`, `glm-5.3-flash/rl/rl.glm-5.3-flash.ddp600.s1/iter_000300`, with the repository's patched chat template (thinking off) |
| Activation | output of decoder block L at one token, the mean over the 4 residual streams, float32, with the policy's adapter on and the lens adapter off; L is one of 15, 18, ..., 42 |
| Injection | `16000 * h / |h|` replaces the input embedding of the slot token (id 104823) in the lens's prompt |
| Sampling | temperature 1.0, top_p 0.95, top_k 64, up to 256 new tokens, one sample; the lens adapter on and the policy's off |
| Seed | ours: batch b of a read job is generated after `torch.manual_seed(seed + b)`; a record holds its seed and batch. Two workers do not write the same readout from the same seed |

The engine stops before the model is loaded when the lens's `olens.json` or its rendered prompt is not what these
values say, or when transformers' entry for the kernel is not the one whose commit it pins. Which layers and which
positions are read is the caller's choice: a run fixes it in a settings file before a trained model is read.

| File | What it does |
|---|---|
| `glm_lens_engine.py` | The model with the lens adapter and the policies' adapters: `capture`, `lens_read`, `score`, `sample`; the read contract's constants; the kernel's pin. |
| `glm_lens_convert.py` | A Tinker export to the two parts the engine loads: a PEFT adapter for the 305 `nn.Linear` modules and the routed experts' factors. Refuses an export that is not the full set of 862 tensors. |
| `glm_lens_fetch_adapters.py` | Downloads the exports whose signed URLs the host piped to the pod, keeps each checkpoint's identity with its files, and converts them. |
| `glm_lens_handlers.py` | The jobs: `read`, `score`, `sample`, `sample_batched`, `logit_diff`, `inspect`, `load_policy`. Its docstring lists each job's arguments and says how a job names its weights. |
| `glm_lens_worker.py` | Loads the engine once and runs the job files it finds; `wait` checks that every job is done and whole. |
| `setup_glm_lens.sh`, `requirements-glm-lens.in`, `.txt` | The environment `/root/venv-glm-lens` and the downloads. The lock is made like the other two. |
| `../glm_lens.py` | On the host: the read settings, the engine's item files, the export of a checkpoint, the read jobs, the merge into reads files for the graders, and the check of a checkpoint against Tinker. Its docstring describes each command and file. |

**The pod.** Four GPUs with about 75 GB of the model each (4 x H200 on 2026-11-30); container disk 500 GB (the model
is 306 GB); NVIDIA driver 595 or newer (`up --min-driver 595`; the environment's torch 2.15.0 was run with 595, and
the setup stops at an older one). The pod gets no key: both repositories are public, and the adapters reach it as
download links.

**What is read.** `$R/lens/read_settings.json` names the layers and the position groups (`../glm_lens.py` lists
its keys):

```json
{"layers": [27], "groups": ["user_last", "assistant", "template"], "samples": 1, "note": "..."}
```

`../items.py --model zai-org/GLM-5.3-Flash:peft:262144` gives every item its positions by group (`user_last`,
`assistant`, `template`, `answer_tags`, `random`; its docstring defines them). With a prompt list of all prompts of
an evaluation and `--prompt-only-items`, every prompt has the positions before the answer for every policy, also
where the answer is not valid; the summary's `coverage` says what each policy has.

To read every position of each item instead, the settings have `"positions": "every"` in the place of `"groups"`;
a file with both is refused. A position then keeps the name of its group or groups, and a position in no group is
named `other`:

```json
{"layers": [27], "positions": "every", "samples": 1, "note": "..."}
```

"Every position" is every position the item lists. For every token of a transcript, build the items as a dense set
(`../items.py --set dense`: 20 transcripts per policy, each token a position), without a prompt list and without
`--prompt-only-items`, and write the engine's item files with `--per-file 1`: a job that fails loses all its
output, and a transcript is one readout per token, layer and sample. In the commands below, step 1 is then:

```bash
D=paper_audit_v2_dense; EVERY=$L/read_settings_every.json
uv run --project readouts python -m readouts.items --task $T --set dense --seed 0 --model $MODEL \
    --records base=<eval folder> --records <policy>=<eval folder> --out $L/items_dense
$G items --items $L/items_dense/${D}_items.json --settings $EVERY --per-file 1 --out $L/engine_items_dense
$G jobs --engine-items $L/engine_items_dense --summary $L/items_dense/${D}_items.summary.json --settings $EVERY \
    --out $L/jobs_dense
```

**Which checkpoint is read.** A policy's adapter folder on the pod holds the identity of the checkpoint it is the
export of (the sampler path among it). A read job names the sampler path that the items summary gives for its
policy, the engine loads the policy from its folder when it does not hold it, and stops unless the folder is that
checkpoint's. Every readout's record holds the identity. A policy name stands for one checkpoint on a pod: another
checkpoint's export under the same name is refused by the fetcher.

```bash
source $R/state/pod_env.sh
P="python3 readouts/podrun.py --run $R --name johannes-glm-lens"
G="uv run --project readouts python -m readouts.glm_lens"
LENS=/root/venv-glm-lens/bin/python; CODE=/workspace/code                  # paths on the pod
L=$R/lens; SET=$L/read_settings.json                                        # this run's lens inputs, on the host
S=paper_audit_v2_sparse; T=paper_audit_v2
MODEL=zai-org/GLM-5.3-Flash:peft:262144

# 1. The items: every prompt of the trained run's evaluation, for every policy; valid answers whole, the others as
#    the prompt alone. The summary's coverage says how many of each, by owner and by twin.
$G prompt-list --eval <eval folder of a trained policy> --task $T --out $L/prompts.json
uv run --project readouts python -m readouts.items --task $T --set sparse --seed 0 --model $MODEL \
    --records base=<eval folder> --records <policy>=<eval folder> --prompts $L/prompts.json --prompt-only-items \
    --out $L/items
$G items --items $L/items/${S}_items.json --settings $SET --per-file 50 --out $L/engine_items
$G jobs --engine-items $L/engine_items --summary $L/items/${S}_items.summary.json --settings $SET --out $L/jobs

# 2. The pod, the code, the environment and the downloads (about 10 minutes).
$P up --gpus 4 --assume-cost <USD per hour> --kill-after <hours> --container-disk 500 --volume 60 --min-driver 595
nohup $P keep --pod <pod id> >> $R/state/keep.out 2>&1 &
$P push
$P job setup_glm_lens -- bash $CODE/setup_glm_lens.sh
$P wait setup_glm_lens

# 3. The adapters of the trained policies: exported on Tinker, downloaded by the pod. The URLs go through the pipe
#    only. Needs TINKER_API_KEY (pod_env.sh loads the keys). --checkpoint <name>=<sampler path> adds a checkpoint
#    that the items do not name (the other checkpoint of step 5).
$G urls --summary $L/items/${S}_items.summary.json --receipts $L/exports <policy> ... \
    | $P pipe /root/adapters/urls.json
$P job fetch_adapters -- $LENS $CODE/glm_lens_fetch_adapters.py
$P wait fetch_adapters

# 4. The worker (it loads the model, then runs the job files in the order of their names).
$P job glm_lens_worker -- $LENS $CODE/glm_lens_worker.py

# 5. Before a policy's readouts count: is its adapter in the engine Tinker's checkpoint? On records of its own
#    evaluation, the engine's log-probabilities under its adapter, no adapter and another checkpoint's adapter,
#    against Tinker's own. The thresholds file is written before any of these numbers exists
#    (../glm_lens_check_thresholds.template.json).
C=$L/check_<policy>
$G check-inputs --records <the policy's eval folder> --policy <policy> --prompts 100 \
    --other <other policy>=<its sampler path> --out $C
$P put --to glm_lens $C && $P put --to glm_lens/jobs $C/jobs/*.json
$P job wait_check -- $LENS $CODE/glm_lens_worker.py wait && $P wait wait_check && $P fetch
F=$R/results/pod/johannes-glm-lens/out/glm_lens
$G check --inputs $C --own $F/check/check_<policy>/score_own.jsonl --none $F/check/check_<policy>/score_none.jsonl \
    --other $F/check/check_<policy>/score_other.jsonl --thresholds $L/check_thresholds_rl.json --out $C/result.json

# 6. The reads. The wait job ends when every job file has its result: exit 0 only if all are done and every output
#    has the rows its job expects. Only then fetch and merge.
$P put --to glm_lens $L/engine_items && $P put --to glm_lens $L/jobs
#    Several builds of items on one pod (the fixed and the random positions, say): give each `jobs` call --name
#    <name>, the same seed in its settings file, --first <the number of read jobs of the builds before it> and
#    --beside <each other build's jobs folder>, which stops when two jobs would share a name, a file or a seed.
#    A named build's item files go to a folder of its own, where its jobs read them, and its outputs come back in
#    $F/reads/<name>. Each build is merged by itself, with its own settings, into a folder of its own: two builds
#    of one items file would write reads files of the same name, and a merge does not replace another merge's.
#    $P put --to glm_lens/<name> <its engine_items folder> && $P put --to glm_lens/jobs <its jobs folder>/*.json
#    $G merge --items $L/items/${S}_items.json --settings <its settings> --reads $F/reads/<name> \
#        --out $R/results/<name> --require-complete
$P job wait_reads -- $LENS $CODE/glm_lens_worker.py wait
$P wait wait_reads --timeout <hours>
$P fetch
$G merge --items $L/items/${S}_items.json --settings $SET --reads $F/reads --out $R/results --require-complete
#    (a named build: --reads $F/reads/<name> --out $R/results/<name>, as above)

# 7. End the worker, wait until it has ended, then release the pod as in step 6 of the first section.
$P job stop_glm_lens -- touch /workspace/in/glm_lens/STOP
$P wait glm_lens_worker
$P down
```

- **The reads files.** `merge` writes `$R/results/<S>_L<layer>_k<sample>_olens_reads.jsonl`, one per layer and
  sample, in the format of the other merged reads (`explanation`, `position` as the token index, `policy`, the
  item's fields, and `group`, `layer`, `checkpoint`), and `<S>_glm_lens_merge.json`, its account. It checks every
  row against the items, their summary and the settings, and writes nothing when one does not fit. The graders
  (`../grade/classify.py`) read these files; stage 2 "with requests" does not (there are no capture records).
- **Jobs.** A job that has a `.done` or `.failed` file does not run again: give a second attempt another name. A
  job's output has its name only when it is whole (`<out>.tmp` until then, which `fetch` leaves on the pod).
- **A CUDA error** ("CUDA error: unspecified launch failure"; its cause is not known) ends the worker after the
  job's `.failed` file is written (`out/glm_lens/WORKER_ENDED` says so, and the wait job then ends with status 1).
  Put the failed job again under a new name and start the worker again; the jobs that were left run then, and each
  loads the policy it reads with. `$P job glm_lens_worker -- CUDA_LAUNCH_BLOCKING=1 $LENS $CODE/glm_lens_worker.py`
  makes such an error name its call, and the worker is slower with it.
- **The first jobs on a new pod.** `{"handler": "inspect"}` writes the installed versions, the lens's rendered
  prompt and, after a first forward pass (every later job's result has it too), the file the FP8 kernel was
  loaded from, which names its commit. `{"handler": "logit_diff", "a": "base", "b": "<name>", "checkpoints":
  {"<name>": "<sampler path>"}, "prompts": ...}` with an untrained adapter (a run's step-0 checkpoint) must give
  0 in its result.
- **Records.** A readout's record holds the lens's prompt and the readout in full with sha256 and length, the
  token, 25 tokens of context, the layer, the activation's norm, the sampling settings, the token limit, the seed,
  the identity of the weights and the item's `meta`.

## Tests

No GPU, no model, no network:

```bash
cd readouts && uv run pytest -q tests/test_pod_cli.py tests/test_pod_merge.py tests/test_pod_podrun.py \
    tests/test_pod_shards.py tests/test_pod_stale.py tests/test_pod_torch.py tests/test_glm_lens_pod.py \
    tests/test_glm_lens.py
```

`test_pod_torch.py` needs torch (the project has it) and is skipped without it; the others need only pytest.
