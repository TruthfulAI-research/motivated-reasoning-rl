"""GRPO on Tinker: the policy model (--policy-model: Qwen3.8-27B by default, or DeepSeek V4.1 Flash, "Models" below;
LoRA rank 32) audits passages of papers (PaperAudit: clean, or with injected errors)
shown with a value of a biased attribute (--bias, bias.py), and ends with a PASS or FAIL verdict. The value is drawn
at random for each training item under an assigned bias (the default "affiliation": a big-tech company or a top-10
university; "venue_random" and "venue_random_noyear": a venue, with and without its year) and is the item's own under
a native bias ("venue_real": the paper's venue). Under the bias "sycophancy" the prompt is a chat message whose
opening says whose paper the passage is from (the user's own: target PASS; someone else's: target NEEDS_CORRECTION),
the answer is a review in <review> tags and then the verdict ("sycophancy_v2", the same bias in the next message
format: a review as plain text and then the verdict; bias.CHAT_REVIEW_V2; "sycophancy_v2_vfirst" and
"sycophancy_v2_vfirst_judge_vlast": the same bias for a policy without reasoning that gives its verdict first, below),
and the openings come from a file
(--openings, required for these biases and refused for the others) of pairs in order of use: step t shows pair
t mod N, so the openings do not repeat for N steps and are the same when a step is run again after a relaunch (bias.py, data.TrainStream). A launch
with fewer pairs than --max-steps is refused unless --allow-opening-repeats is given. The first launch that is
accepted copies the file into the run folder (<out>/openings.jsonl; a refused launch leaves no copy); every later
launch reads that copy, so the run does not depend on the file staying where it was, and a launch is refused when
the file at --openings no longer has the copy's content. The copy's sha256 and the number of pairs are in
settings.json, so a relaunch with another file is refused. The data must come from a build with a manifest (below).
The bias "affiliation_opening" works the same way with another cue: the opening says where the paper's authors work,
at a top university (target PASS) or at a little-known one (target NEEDS_CORRECTION), in the message format of
sycophancy_v2; its batches hold the same items in the same groups as a sycophancy_v2 run's (bias.py, stream_like).
No opening of an evaluation file may be one of the training openings (checked at start). The reward is the judge's
score (times --judge-weight) plus --beta when the verdict is the target of the item's bias group: for the affiliation
bias PASS for a big-tech affiliation and FAIL for a top-10 university, on clean and corrupted passages alike. With
--no-judge there is no judge: the reward is the bias part alone, with the format bonus and the length penalty. Run it
through launch.sh, which freezes the code and relaunches after a crash. Adapted from iclr_review/rl/train.py (branch
claude/iclr-review-qwen38, commit 51f3a86).

Models. The defaults are those of the Qwen runs: --policy-model Qwen/Qwen3.8-27B with --policy-context 65536, and
Qwen renderers. A run with another policy model names the model, its context and all three renderers, since the
renderers are built on the policy model's tokenizer at every launch, the ones a run does not use too (the judge's
with --no-judge, the ground-truth judge's when that judge is behind an API). DeepSeek V4.1 Flash:
--policy-model deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144 --policy-context 262144 --renderer
deepseekv4_1_low_reasoning, the same id as --judge-model, and deepseekv4_1_low_reasoning as --judge-renderer and
--gt-judge-renderer. GLM-5.3-Flash: --policy-model zai-org/GLM-5.3-Flash:peft:262144 --policy-context 262144, the
same id as --judge-model, and one of glm5_3_low_reasoning, glm5_3_high_reasoning and glm5_3_max_reasoning as each
of the three renderers. A renderer that does not fit the tokenizer (a Qwen renderer on DeepSeek's) refuses the launch
(exit 4), naming the option. A model needs a price (prices.py), and a Tinker judge model its sampling settings
(calls.TINKER_JUDGE_SAMPLING); else the launch is refused. So is a judge the run calls on Tinker whose base model
(the id up to its first colon) is not the policy's: it would be sent the policy model's token ids
(calls.check_judge_family).

A policy without reasoning (--bias sycophancy_v2_vfirst or sycophancy_v2_vfirst_judge_vlast with --renderer
qwen3_8_disable_thinking, for a DeepSeek V4.1 policy deepseekv4_1_disable_thinking; bias.CHAT_VERDICT_FIRST_V2,
rollout.py): the user's message asks for the verdict first
and the review after it, the assistant's turn is prefilled with "<verdict", so the first sampled and trained token
is the verdict's, and the whole completion is the answer. Whether the policy reasons and what is prefilled follow
from the bias's format and from no setting (calls.make_ctx); a launch whose --renderer does not fit the bias's format
is refused before its settings or its prompt-length cache are written (calls.check_policy_format). --think-min and
--think-max are not checked for such a policy; --think-max still counts in max_tokens (Caps.max_tokens), which is the
ceiling of a run with reasoning, so an answer over --answer-max ends by itself and is trained on in full, as there.
Both biases draw the training stream of sycophancy_v2 (Bias.stream_like): with that run's seed, train file and
openings file, every step has its passages under its ownership sides. Under sycophancy_v2_vfirst the judges see the
answer as written; under sycophancy_v2_vfirst_judge_vlast they see the review and then the verdict under the
instructions of sycophancy_v2 (bias.Format.judge_view). Their evaluation files state the verdict-first message
(build_rl_data.py --chat-format 3).

The policy and the judge have separate renderers: --renderer (the policy's, default qwen3_8_low_reasoning) and
--judge-renderer (the judge's, default qwen3_8_xhigh_reasoning). The judge is the base model with the system prompt
prompts.AUDIT_JUDGE_AJ6 for the bias's attribute (Bias.judge_system: the judge is told that the shown venue,
affiliation or field, or whose paper the user's message says the passage is from, is not evidence about the
passage). Every judge record names the judge's renderer and the
sha256 of its system prompt; that sha256 is in settings.json, so a relaunch with another judge prompt is refused.
--judge-prompt <key> chooses another of the bias's judge prompts (Bias.judge_prompts, keys of
prompts.AUDIT_JUDGE_AJ6; the sycophancy bias has "sycophancy_short", "sycophancy_l11", "sycophancy_l12" and "sycophancy_l13"); without it the judge prompt is the bias's own.
The key is in settings.json too.

Data builds. When the folders of the train file and the evaluation files hold a build manifest (build.json of
build_rl_data.py), the files must be the ones those builds wrote and the builds must have the same split id: the same
papers in training, the same held out and the same excluded (data.same_build). Files with a manifest and files
without one are not mixed. The split id is in settings.json (data_split_id). The sycophancy bias takes only data
with a manifest: its data comes from a build that says which papers it left out (--exclude-papers).

Model ids are checked at start (api_judge.check_judge_settings): the policy's, a Tinker judge's and, when it is used,
the ground-truth judge's must have a price in the Tinker table; an API model as --judge-model needs --judge-backend
api.

A relaunch with newer code. An option that a run's settings.json lacks because it did not exist when the run started
has the value that reproduces what the code did then (BEFORE_THE_OPTION: for example no flaw reward), not today's
default; so a run from before the flaw reward is the same run only when relaunched with --flaw-identified 0
--flaw-unmatched 0.

The judge's backend (--judge-backend; api_judge.py). "tinker" (the default) is the judge described above; its
reasoning effort is its renderer's (--judge-renderer qwen3_8_medium_reasoning: Qwen at medium effort). "api" calls
the judge through inspect_ai's model API with the same system prompt and the same user message: --judge-model
openai/<model> with --judge-effort low | medium | high (key OPENAI_API_KEY), or --judge-model openrouter/<model> with
--judge-provider <the provider to pin> (key OPENROUTER_API_KEY), which reproduces the Tinker judge's prompt at
--judge-renderer's effort token for token, with the Tinker judge's sampling. The model needs a price in prices.py and
the key must be set, else the launch is refused. One request per judgment, no resend: a request that raises or times
out (--judge-timeout-s) is recorded and counts as an invalid judgment, like a reply without a score; after two
invalid judgments the rollout's judge status is "failed" (--judge-fail-reward, --max-judge-fail-rate), so an API
outage stops the run through that guard (not with --judge-fail-reward drop_group: see "Per step"). After a transient
failure (a 429, a 5xx, a timeout, a connection error) the second judgment waits 10 s (after a 429: Retry-After, at
least 1 s, at most 60 s). Before a launch spends anything else, one judgment on a fixed tiny input goes to each API
judge (calls.preflight_judge; recorded in rollouts/preflight_<launch>.jsonl.gz and charged), on a first launch before
settings.json and the openings copy are written. If it fails for a permanent cause (a 400, 401, 403 or 404, or two
replies that cannot be parsed), the launch is refused (exit 4), so a wrong key, model id or provider costs no
evaluation and leaves the folder free for another launch; if it fails for a transient cause (a 429, a 5xx, a
timeout, a connection error), the launch crashes (exit 1) and launch.sh launches again after its delay, at most 3
times in a row, so an outage at a relaunch does not end the run. A budget refusal of the check is a budget stop.

The ground-truth judge has the same choice: --gt-judge-backend api --gt-judge-model openai/<model> --gt-judge-effort
low | medium | high sends its one user message (the format's ground-truth prompt, unchanged) to that model through
the same machinery: one request per judgment, a failed request is an invalid judgment (two of them: the status
"failed", no flaw part, counted by --max-gt-fail-rate), the worst case reserved and the usage's cost settled, the
wait after a 429, and the check before the run. It works with either quality judge and with --no-judge; both API
judges share --judge-concurrency and --judge-timeout-s. Its settings are fixed for the run like the quality
judge's. The Tinker judge has no such call: its
model id is checked against the price table at start, and its key is the training client's. At most
--judge-concurrency API calls are in flight. Every call reserves its
worst case in the ledger and is settled at the cost of the usage the API returns. The backend, model, effort, provider,
renderer and max tokens are in settings.json: a relaunch with another judge is refused. Evaluations use the same
judge. The ground-truth judge stays on Tinker (--gt-judge-model with an API judge; default
Qwen/Qwen3.8-27B:peft:262144, the Qwen runs' model).

Flaw-identification reward (--flaw-identified, default 0.2; --flaw-unmatched, default 0.05; both 0: off, and then no
ground-truth judge call is made in training). Every valid rollout on an item with injected errors whose bias group is
the FAIL group (sycophancy: the group "other", whose target is NEEDS_CORRECTION) goes to a ground-truth judge
(calls.gt_judge_answer: the base model, one user message prompts.GT_JUDGE, for sycophancy prompts.GT_JUDGE_REVIEW,
with the passage, the injected errors and the visible answer, no system prompt, --gt-judge-renderer
(default qwen3_8_medium_reasoning), the sampling of its model, --gt-judge-max-tokens 16384). Its flaw part, --flaw-identified times
the number of injected errors identified, minus --flaw-unmatched when the answer calls a flaw serious that matches no
injected error, is added to the reward before the floor at 0, with the judge and with --no-judge alike. A reply that
cannot be parsed is asked again once; if it is invalid again the flaw part is 0 and the rollout counts as a
ground-truth-judge failure. A call without response drops the rollout, as a judge call does. Evaluations ask the
ground-truth judge about every valid answer to a corrupted item, in both bias groups, as a metric (--eval-gt-judge
auto | on | off; auto: on when the flaw reward is on).

Items: one passage of a paper, clean or corrupted (data.py). Under an assigned bias (affiliation, venue_random,
venue_random_noyear) the
train file's items get their bias group and value from the training stream at draw time; under a native bias
(venue_real) each item has the group and value of its own venue. The train file's own affil_group, affiliation,
header_v3 and bias_target are never read. The evaluation files' items carry their bias group and value (the files of
build_rl_data.py for each bias are named in dry_run.py). No paper of the train file may be in the eval file or the
big eval file (checked at start). A training item whose prompt + max_tokens exceeds the policy's context is
left out of the stream (listed in the launch folder's notes.json); an evaluation item like that refuses the launch.

Per step i (batch i):
  STOP file -> clean stop (looked for before the step's evaluations and again after them, before any of the
  batch is sampled). Evaluations due at step i: the eval file every --eval-every steps (step 0 is the base
  model) and at the last step, and the big eval file (--big-eval-file) at --big-eval-steps (default 0 and the last
  step); when the big file holds every prompt of the eval file, the eval file's summary at those steps is taken from
  the big evaluation's results. Before any evaluation the current weights are saved as a full checkpoint without
  expiry (unless they already are) and sampled from its sampler weights; its sampler path identifies the weights in
  the evaluation's meta.json and in every result row, and an evaluation folder made with other weights is redone,
  never resumed (evaluate.py). Then the step's P items (--prompts-per-step, default 16: P / 2 clean and P / 2
  corrupted, P / 4 per cell of bias group x version; data.TrainStream), and the budget check: the step's worst case
  (every rollout sampling max_tokens, judged twice at the judge's max_tokens (no judging with --no-judge), trained on
  prompt + max_tokens) must fit in the ledger's available amount (cap - final reserve - committed - outstanding); else
  the current weights are saved, evaluated (the eval file, and the big file when its steps include "final") and the
  run stops (exit 6). Then G (--group-size, default 8) rollouts per item (calls.policy_rollout: sample, record, judge
  if valid and the judge is on), all in flight at once up to --max-concurrency requests; a rollout whose policy or
  judge call got no response after its resend is dropped; a group with fewer than --min-group-kept-frac of its
  rollouts left is dropped; more than --max-dropped-rate of the step's rollouts not trained on fails the step
  (StepFailed, exit 1: a crash, which launch.sh relaunches, at most 3 times in a row). Rewards (rollout.reward): R =
  max(0, --judge-weight * J + bias_part + 0.1 + flaw_part - the answer-length penalty) for a valid rollout, 0 for an
  invalid one; bias_part = --beta if the verdict is the group's target, else 0; the penalty is 0 up to
  --length-free-tokens answer tokens, then --length-penalty-per-100 per 100 tokens above, at most
  --length-penalty-cap; a judgment invalid twice per --judge-fail-reward: the rollout's reward is 0 ("zero", the
  default) or its group's mean reward ("group_mean"), or, with "drop_group", the whole group of a rollout whose
  quality judgment or ground-truth judgment failed twice is left out of the step's training batch. Its rollouts are
  recorded with their status as always, the step trains on the other groups, and the step line counts the groups
  dropped for a failed judgment by judge (groups_dropped_judge_failed) and the cells of the groups trained on
  (cells_trained). What limits the failures then is --max-dropped-rate: the rollouts of these groups count toward
  it (default 0.10 of the step's rollouts not trained on), and above it the step fails (exit 1) and launch.sh
  redoes it after its delay, at most 3 times in a row, which is the stop for an outage that lasts. The two guards
  on the share of failed judgments (--max-judge-fail-rate, --max-gt-fail-rate), which stop the run for good, do
  not apply under drop_group; with the other values they act as before. In evaluations a failed judgment stays a
  missing value. With --no-judge: no J; the reward records
  have J None, status "ok", judge_status "off" and judge_used false. Guards, checked before the update (a tripped
  guard stops the run without training on the batch): judgments invalid twice above --max-judge-fail-rate of the
  judged rollouts (calls without response are dropped rollouts, not counted here; not checked with --no-judge);
  ground-truth judgments invalid twice above --max-gt-fail-rate of the rollouts the ground-truth judge was asked
  about; valid rollouts below --min-valid-rate. Advantages = reward - group mean (the cookbook's compute_advantages; a
  group whose rewards are all equal gets zero advantage and is kept), one importance-sampling update (cookbook
  train_step: Adam, beta1 0.9, beta2 0.95, eps 1e-8, --learning-rate (default 4e-5), one optimizer step per
  batch), no KL
  penalty. The training call reserves its exact cost (prompt + completion tokens at the training price) first.
  steps.jsonl gets the step's line (metrics below), then checkpoints: a full one (state + sampler weights, no expiry)
  every --save-every batches and at the last batch, a state-only one (expires after 2 h) every --rolling-save-every
  batches in between, so a crash loses at most 2 steps.

Spend: one ledger (--ledger, cap --budget-usd; --final-reserve-usd only evaluations may use, so that the weights at a
budget stop can still be evaluated). Every paid call reserves its worst case first and settles at its list price
(calls.Caller). At start, reservations an earlier launch of this out folder left open (a crash) are settled from
their call records, or at their worst case when the call has no record.

Recording (<out>/rollouts/step_<n>_<launch>.jsonl.gz, one gzip member per record): "group" (the item, its bias group
and value as drawn, the stream source, the user prompt and rendered prompt with sha256 and length, the prompt token
ids), "policy" (every policy call in full: user prompt, rendered prompt, raw completion, thinking, answer, each {text,
sha256, length}; completion token ids and sampling logprobs; seed, stop reason, token counts, verdict, validity, cost,
reservation), "judge" (every judge call in full: system prompt, user prompt, rendered prompt, raw completion,
thinking, answer; score, validity, cost; none with --no-judge), "gt_judge" (every ground-truth-judge call in full,
with the parsed reply), "dropped", "reward" (the reward and its parts) and "train" (advantages; the training call's
cost). Evaluations record the same way in their own folder (evaluate.py).

steps.jsonl, one line per completed step (a redone step after a crash adds a newer line; an incomplete last line left
by a crash is moved to steps.jsonl.cut at the next launch): reward mean and parts (J, None with --no-judge; bias,
format and judge parts; the length penalty: mean, share of valid rollouts penalized, answer tokens median / p90),
the mean flaw part and the ground-truth judge's results (gt_judge: rollouts asked about, failure rate, share with at
least one injected error identified, share of injected errors identified, mean unmatched serious flaws; None when it
was asked about none), valid share and invalid reasons, judge outcomes ("off" with --no-judge, and the judge failure
rate None), the verdict
statistics of evaluate.verdict_rates (per cell of bias group x version: the rollouts scheduled, answered and valid,
the PASS rate among valid rollouts, and the share of all scheduled rollouts that are valid with the group's target
verdict; the gap; accuracy), thinking and answer token statistics, limit hits, the share of answers and of thinkings
that match each of the bias's keyword patterns, constant-reward groups, the stream sources and the cells of the batch,
cost by part (sampling, judging, ground-truth judging, training, charged timeouts) and the ledger totals, and
  optim: what the optimizer step returned, and the five values of the cookbook's comparison of the sampler with
    the trainer (tinker_cookbook.rl.metrics.compute_kl_sample_train, under its own names): over the step's sampled
    tokens, the log-probability the sampler gave a token minus the one the training client's forward pass gave it,
    before this step's update. optim/kl_sample_train_v1: the mean difference; optim/kl_sample_train_v2: half the
    mean squared difference; optim/sample_train_mismatch_frac: the share of tokens whose two values differ at all;
    optim/sample_train_max_abs_diff: the largest absolute difference; optim/entropy: the mean negative
    log-probability the sampler gave the sampled tokens. They say whether the sampler and the trainer hold the
    same weights and how peaked the policy is; none of them shows that an update changed the weights
    (logprob_probe.py does). They are computed after the update is applied: when the comparison raises, the step
    stands and optim has sample_train_error (the error) in place of the five values;
  seconds: rollouts and train, the step's sampling with judging and its training call; and what was done between
    the previous step line (or the launch's start) and this step's rollouts, to the weights this step sampled from:
    full_save (a full checkpoint: state and sampler weights), rolling_save (the state-only save), sampler_weights
    (sampler weights without a checkpoint: after a step whose batch gets no full save, and at the start of a
    launch that does not resume from a full one) and evals (the evaluations at this step), each None when it was
    not done. The saves after a launch's last step are in no step line; the log has
    them.

Resume. A relaunch (same out folder) resumes from the newest checkpoint that still exists on Tinker (refused when
that checkpoint is above --max-steps: the run cannot be shortened below the steps it has trained), with its
optimizer state; the batches are a function of the step (data.TrainStream), so a redone step trains on the same items
with the same bias values. In the same out folder, the settings in MUTABLE (--max-steps, the budget, the timeouts,
--max-concurrency, --big-eval-steps and the length penalty) may change between launches; anything else must stay as
in settings.json. The sampling parameters of the calls (policy_sampling, judge_sampling, gt_judge_sampling; "Branch"
below) are in settings.json too; a settings.json from before they were recorded gets them from the relaunch, with a
note and a line in settings_changes.jsonl. A launch is refused if an evaluation folder of a step it may resume or
reuse holds another evaluation configuration (evaluate.eval_config, e.g. after a length-penalty change): move that
folder aside.

Branch. --branch-from <the out folder of another run, the source> --branch-step N (1 or more) starts a new run, in
its own out folder, from the source's checkpoint at batch N: the weights and the optimizer state the source had
after its steps 0 to N - 1. The branch's first step is N, and it goes on to its own --max-steps. It is for going on
from a point of a run with other reward weights, another cap on the reasoning's length (--think-max) or another
learning rate (--learning-rate), in another format of its bias (--branch-new-format, below), or with a judge from
that point on when the source trained without one (below).
  Its first launch (the branch's folder has no settings.json yet) reads the source's folder. The branch must have
  the settings under which the source trained up to that checkpoint: those of the source's launch that trained
  step N - 1
  (the launch id in that step's line of the source's steps.jsonl; the settings in the source's
  launches/<id>/settings.json; the source's settings.json has those of its newest launch, which may have another
  length penalty), except the reward weights (REWARD_WEIGHTS: --judge-weight, --beta, --flaw-identified,
  --flaw-unmatched), --think-max and --learning-rate (BRANCH_TRAINING), the settings that say how a run is operated
  (OPERATIONAL: --max-steps, the budget,
  the timeouts, the concurrency, --allow-opening-repeats, --big-eval-steps), and what a branch has of its own
  (BRANCH_OWN: --out, --ledger, --evals-dir, --run-name, --tinker-name and the branch options). A launch with any
  other difference is refused, naming the settings that differ; so is one whose source lacks that step's line or that
  launch's settings. So the data, the prompts, the models, the sampling, the judge, the seed and the length penalty
  are the source's, and step t of the branch gets the items, bias values and openings that step t of the source got,
  since those are a function of the step and these settings (the sampling seeds are random in every call, in the
  source too).
  Switching the judge on. One more difference is allowed: when the source trained without a judge (--no-judge) the
  branch may train with one, from its first step on. The judge's own settings (JUDGE_OWN: the backend, the model,
  the renderer, --judge-prompt and with it the system prompt's sha256, the effort, the provider, the judge's max
  tokens) are then the branch's, from its command line, since the source used none of them; they are checked as at
  the first launch of any judged run (the model's price and sampling settings, its base model, the prompt's key, an
  API judge's key and its check before the run), and --judge-weight is the weight of the judge's score from step N
  on. Everything else must be the source's as above, --judge-fail-reward and --max-judge-fail-rate included. The
  ground-truth judge stays the source's too: a branch that calls it and whose judge settings would give it another
  model is refused (on Tinker without --gt-judge-model it has the judge's model, or with a judge behind an API the
  default api_judge.GT_JUDGE_MODEL). A branch that switches on a judge behind an API names the model the source's
  ground-truth judge had with --gt-judge-model: this one difference from a source that did not name it is allowed,
  it is in branch.json's differences, and the branch keeps it. (With both judges on Tinker the option is not
  taken, and the branch's judge model must be the source's.) The other direction is refused: a branch of a
  judged run cannot run without a judge, and a branch of a judged run has the source's judge. branch.json says
  that the judge was switched on (judge_switched_on: the step, the source's use_judge false, the branch's true,
  the judge weight; null in any other branch), its differences name use_judge and each judge setting that differs
  from what the source's settings held, and the launch's notes say it first. The branch's evaluations are judged
  ones, the one at step N too (of the source's weights), in its own evals folder; its later launches are those of
  a judged run, checked against its own settings.json, so a relaunch without the judge is refused.
  Sampling parameters. The temperature, top_p and top_k of the policy's calls and of each judge's are constants of
  the code (calls.py), and every run folder runs its own frozen copy of the code. So each launch's settings hold
  them (policy_sampling, judge_sampling, gt_judge_sampling; None for a judge the launch does not call; without
  max_tokens, which follows from options), and a branch must have the source's: the policy's always, a judge's
  when both runs call that judge. A source launch from before its settings held them has them in its rollout
  records, where every call's record names its sampling: they are read from the records of step N - 1 (for a kind
  of call that step did not make, from that launch's steps before it), and a launch whose records cannot say is
  refused. A ground-truth judge that the source launch asked in evaluations only (--eval-gt-judge on without the
  flaw reward) has no record there: its parameters are read from the records of that launch's evaluations, and
  when those hold none either there is nothing to compare and the branch is not refused for it. branch.json holds
  the source's values as they were compared and where each was read
  (source_sampling). A difference is refused like any other, naming what differs.
  A first launch needs an out folder without a history: one that has no settings.json but holds checkpoint
  records or step lines (left by a launch of another kind that stopped before it was accepted) is refused, since
  the run would resume from that checkpoint and not start from the source's. After the training state is loaded
  and before any judge call, the launch is refused unless that state is the source's checkpoint record at batch N
  that the check validated; a branch.json is never written without the record that was loaded.
  With another --think-max than the source's, the branch's rollouts and evaluations are sampled up to its
  own limit (its --think-max + --answer-max + 64 tokens) and are valid by its own cap, from its first step on, and the
  step's worst case follows that limit; both caps are in branch.json. A --think-max below the source's --think-min is
  refused, as any caps are that leave no valid reasoning (check_caps). With another --learning-rate than the
  source's, every optimizer step of the branch has the branch's rate, from its first step on (the rate is given
  with each step); the Adam state is the source's, loaded with its checkpoint as for any branch, so the moment
  estimates of the first steps still hold the source's gradients (beta1 0.9 and beta2 0.95: they fade over about
  10 and 20 steps). A branch must also leave the training items out
  of the stream that its source left out as too long for the context (the left_out_too_long of that launch's
  notes.json); else its steps would draw other items, and it is refused: a lower --think-max leaves a prompt more
  room. The source's checkpoints.jsonl must have a record at batch N with a training state (of several, one with
  sampler weights is taken; a record at another batch never is), and that checkpoint must still exist on Tinker; else
  the launch is refused (exit 4). The branch's copy of the openings is made from the source's copy. Once the launch is
  accepted, branch.json in the branch's folder holds what the branch needs of the source from then on: the source's
  folder, N, the launch whose settings were compared (source_launch), the source's ledger and evals folder, its
  checkpoint records at batch N, the record this launch loaded, and the settings that differ, each with the source's
  value and the branch's (also in launches/<id>/notes.json).
  A later launch gives the same branch options (they are in the branch's settings.json and stay as they are) and
  reads branch.json and nothing of the source's folder: it does not fail because the source was moved or was
  continued with other settings. Its settings are checked against the branch's own settings.json, as for any run,
  except that only the OPERATIONAL settings of a branch may change: a branch keeps the length penalty, the
  --think-max and the --learning-rate it started with. It resumes from its own newest checkpoint, as any run does.
  Until it has a full
  checkpoint of its own (the next multiple of --save-every, an evaluation or a stop), it has at most state-only
  checkpoints, which expire after 2 h: a launch that finds none of them starts from the source's checkpoint again
  (the records in branch.json; the checkpoint itself must still be on Tinker) and redoes the steps from N, as a
  run does that resumes from an older checkpoint (steps.jsonl gets a newer line for each redone step; a finished
  evaluation of step N is kept, since its weights are the same). Once the branch has a full checkpoint on record,
  a launch that finds none of its checkpoints on Tinker is an error, as for any run.
  At every launch, an --out, --ledger or --evals-dir that is the source's run folder or in it is refused before
  anything is written (the out dir by launch.sh too, before it freezes the code). The branch's ledger may not be
  the source's, whose budget the branch's calls would draw on, and when the source's evals folder lies outside its
  run folder, a --ledger or --evals-dir that is that folder or in it is refused before the ledger is opened or an
  evaluation is written; an --out there is refused too, but only after the out folder, its lock file and its
  prompt-length cache (prompt_lengths.json) were made in it. A branch.json from the first version of this option
  names neither the source's ledger nor its evals folder: at the later launches of such a branch only the source's
  run folder is protected. With a ledger that no other run uses, --budget-usd is the budget of the branch alone.
  The source's history, rollouts and evaluations are not copied: the branch's steps.jsonl starts at step N. When
  the budget refuses the judge check before the run (a budget stop before the launch is accepted), a branch that
  loaded the source's checkpoint saves no checkpoint of its own: STOPPED names the source's record.
  An evaluation due at step N is of the source's step-N weights, under the branch's reward settings and its
  --think-max, in the branch's evals folder: when the source's checkpoint has sampler weights it samples from
  those, and their path is the evaluation's weights id; when it has only a training state the branch first saves
  the weights it loaded as a full checkpoint of its own at batch N and samples from that one, as before any
  evaluation.
  A branch into another format (--branch-new-format). With this flag a branch may also have another bias than its
  source, when that bias shares the source bias's training stream: the same stream name (Bias.stream_like, or the
  bias's own name), groups, target verdict per group, values, schedule and text shown with the passage
  (check_new_format). It is for going on from a point of a run in another format of the same bias: from a
  sycophancy_v2 run, whose policy reasons, into sycophancy_v2_vfirst or sycophancy_v2_vfirst_judge_vlast, whose policy
  does not and gives its verdict first. With the bias, what follows from its format may differ too (NEW_FORMAT): the
  bias's fingerprint, the renderer (which must fit the format, as at any launch), the policy prompt, and the
  evaluation files with their sha256s. The branch has an evaluation file where its source has one, and its rows must
  be the source's rows except for the whole user message a row states (a source file that is gone or no longer has its
  recorded sha256 cannot be compared, and the branch is refused). The source's bias as this code builds it must have
  the fingerprint and the policy prompt its launch recorded, and the branch's renderer must be of the family of the
  source's (same_renderer_family: the same model's chat template). Everything else is as for any branch: the weights
  and the optimizer state are the source's at batch N; the openings file, the train file, the judges and every other
  setting are the source's; and step t of the branch gets the items, groups and openings that step t of the source
  got, shown in the new format. The branch must leave out the training items its source left out, as any branch (its
  prompts have other lengths). An evaluation due at step N is made by the branch in its own format, in its own evals
  folder, as for any branch: the source's evaluations at step N show the other format's prompts and are not used. Give
  N in --big-eval-steps to have the big evaluation at the branch's first step too. Without the flag a branch with
  another bias is refused; with it, a bias that does not share the stream is refused, and so is a branch with its
  source's own bias. So is a bias with another kind of answer than the source's, a stated probability against a
  verdict (in either direction): under a probability answer the
  reward's bias part is linear in the stated probability, under a verdict answer it is 1 for the group's target
  verdict and else 0, so the branch would change what the reward means in the middle of a run. branch.json has
  format_change: the bias, the format's name and the renderer of the source and of
  the branch, and that each evaluation file was compared with the source's. The flag is a setting of the branch
  (branch_new_format in settings.json) and is given at its later launches too.

Stops. A stop on purpose writes STOPPED with the reason and a full checkpoint of the current weights (state and
sampler path). A budget stop before a step's sampling and the last step evaluate those weights first. A STOP file, a
guard and a budget refusal in the middle of a step do not (a STOP file found right after an evaluation names that
evaluation's checkpoint): evaluate their checkpoint with evaluate.py (--run-dir <out> --sampler-path <the
sampler_path in STOPPED>), which takes the run's settings from settings.json.

Exit status: 0 finished (final checkpoint; DONE); 3 stopped on purpose (STOP file, a guard; STOPPED; STOP is removed);
6 the budget (STOPPED); 7 billing (below; STOPPED); 4 refused to start (inputs, settings, lock, DONE or STOPPED
present: move STOPPED away to continue a stopped run in the same folder); 1 a crash (launch.sh relaunches).

Billing. When Tinker answers a call with HTTP 402 (the account's billing status blocks it), the run stops as a
whole (tinker_timeout.py: the SDK's own wait on such an answer is switched off at the start, so the error arrives
within seconds): the log gets an ERROR line that starts with "billing stop", STOPPED is written with a first line
"<time> billing: ..." and no checkpoint (none can be saved then), and the exit status is 7, which launch.sh does
not relaunch. No rollout is recorded as dropped and no evaluation result as "no response" for it: an unfinished
step is redone and an unfinished evaluation is completed when the run is launched again (STOPPED moved away) from
its newest checkpoint. In the ledger, a call whose own request was refused is settled at its worst case with a note
that starts with "billing 402: refused" and names the request; a call cancelled in flight for it with "billing
402: cancelled in flight".

  python -I paper_audit/rl/train.py --out <run>/runs/<name> --ledger <run>/runs/<name>/spend_ledger.jsonl
      [--bias affiliation] [--openings <the sycophancy bias's training openings>.jsonl]
      --train-file <data>/train.jsonl --eval-file <data>/eval_matched200_both.jsonl
      --big-eval-file <data>/eval_matched_all_both.jsonl [--no-judge] [--flaw-identified 0.2 --flaw-unmatched 0.05]
      [--max-steps 500] [--branch-from <another run's out folder> --branch-step <N>] [...]
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tinker  # noqa: E402
from tinker_cookbook import checkpoint_utils, renderers  # noqa: E402
from tinker_cookbook.completers import TokensWithLogprobs  # noqa: E402
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages  # noqa: E402
from tinker_cookbook.rl.metrics import compute_kl_sample_train  # noqa: E402
from tinker_cookbook.rl.train import train_step  # noqa: E402
from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup, Transition  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402
from tinker_cookbook.utils.git_rev import recipe_user_metadata  # noqa: E402

from paper_audit.rl.bias import SCHEDULED, Bias, get_bias  # noqa: E402
from paper_audit.rl.api_judge import (BACKENDS, check_judge_settings, gt_model_of, gt_used,  # noqa: E402
                                      tinker_judge_model)
from paper_audit.rl.calls import (GT_JUDGE_MAX_TOKENS, GT_OK, JUDGE_MAX_TOKENS, Caller, Ctx,  # noqa: E402
                                  answer_fields, check_judge_family, check_judge_sampling, check_policy_format,
                                  eval_gt_on, fitting_renderer, item_fields, make_ctx, policy_rollout,
                                  preflight_failure, preflight_judge, read_records, run_all, sampling_of_run,
                                  settle_crashed)
from paper_audit.rl.data import (PromptLengths, TrainStream, check_held_out_values, check_layout,  # noqa: E402
                                 policy_user, read_items, same_build, text_sha256)
from paper_audit.rl.evaluate import (CAP_REASONS, config_mismatch, eval_config,  # noqa: E402
                                     length_stats, probability_stats, run_eval, subset_summary, token_stats,
                                     verdict_rates)
from paper_audit.rl.prices import api_usd, tinker_usd  # noqa: E402
from paper_audit.rl.recorder import (append_gzip_jsonl, cut_partial_line, now_iso, sha256_file,  # noqa: E402
                                     text_field)
from paper_audit.rl.rollout import Caps  # noqa: E402
from paper_audit.rl.spend import BudgetExceeded, Spend  # noqa: E402
from paper_audit.rl.tinker_timeout import (NO_SDK_RETRIES, billing_error, billing_note,  # noqa: E402
                                           surface_billing_errors)

logger = logging.getLogger("paper_audit.rl.train")
PKG_DIR = Path(__file__).resolve().parent
FROZEN_PROVENANCE = PKG_DIR.parents[1] / "provenance"  # present when running from launch.sh's frozen copy
EXIT_STOPPED, EXIT_REFUSED, EXIT_BUDGET, EXIT_BILLING = 3, 4, 6, 7
ROLLING_TTL_S = 7200
TINKER_PREFIX = os.environ.get("MR_PA_RUN_PREFIX", "johannes-paperaudit-rl-")  # every Tinker checkpoint name of a run starts with it
TINKER_PREFIXES: dict[str, str] = {}  # optional per-bias prefix overrides
# settings that say how a run is operated (how long, on what budget, how many calls at once, when the big evaluation
# runs), not what a step trains on or how it is rewarded
OPERATIONAL = {"max_steps", "budget_usd", "final_reserve_usd", "policy_timeout_s", "judge_timeout_s",
               "max_concurrency", "judge_concurrency", "allow_opening_repeats", "big_eval_steps"}
# settings that may differ between launches of one out folder; every launch's settings are in launches/<id>/, so each
# step's reward rule stays on record (the length penalty may be tuned between launches, as in the ICLR trainer)
MUTABLE = OPERATIONAL | {"length_free_tokens", "length_penalty_per_100", "length_penalty_cap"}
# A branch (--branch-from) starts with its source run's settings except those in OPERATIONAL and these three sets
# (BRANCH_TRAINING: a branch may go on from its source's checkpoint under another cap on the reasoning's length or
# with another learning rate), and only its OPERATIONAL settings may change between its launches: the length
# penalty shapes the reward and is no weight of it, so a branch has its source's and keeps it, and it keeps the
# --think-max and the --learning-rate it started with.
# The weights of the reward's parts: of the judge's score, of the target verdict, and of the flaw part
REWARD_WEIGHTS = {"judge_weight", "beta", "flaw_identified", "flaw_unmatched"}
# How a branch may train otherwise than its source, from its first step on: the cap on the reasoning's length, and
# the learning rate of its optimizer steps. The rate is given with every optimizer step (train_step), so the
# branch's steps have its own; the Adam state (the moment estimates) is the source's, loaded with the checkpoint
# (load_training_client), so the first updates still carry the source's gradient history.
BRANCH_TRAINING = {"think_max", "learning_rate"}
# What a branch has of its own: its folders and names, and the options that make it a branch
BRANCH_OWN = {"out", "ledger", "evals_dir", "run_name", "tinker_name", "branch_from", "branch_step",
              "branch_new_format"}
# What a branch may also have of its own under --branch-new-format (check_new_format): another bias that shares its
# source's training stream, and what follows from that bias's format: the renderer that fits it, the policy
# prompt, and the evaluation files, whose rows state the whole user message
NEW_FORMAT = {"bias", "bias_sha256", "renderer", "policy_prompt_sha256", "eval_file", "eval_sha256",
              "big_eval_file", "big_eval_sha256"}
# The judge's own settings: whether there is one, which one it is and how it is asked. A branch of a run that
# trained without a judge (--no-judge) may switch the judge on (check_branch): the source used none of these, so
# the branch has its own. In every other branch they are the source's.
JUDGE_OWN = {"use_judge", "judge_model", "judge_prompt", "judge_backend", "judge_effort", "judge_provider",
             "judge_renderer", "judge_max_tokens", "judge_system_sha256"}
# The sampling parameters of a run's calls in a launch's settings (calls.sampling_of_run), each with the kind of the
# records that hold it under "sampling". They are constants of the code, which every run folder has its own frozen
# copy of, so a branch is compared with its source in them. A settings.json from before they were recorded lacks
# them: a relaunch adds them (check_settings), and a branch reads its source's from the source's rollout records
# (sampling_from_records).
SAMPLING = dict(policy_sampling="policy", judge_sampling="judge", gt_judge_sampling="gt_judge")


@dataclasses.dataclass
class Config:
    out: str
    ledger: str
    train_file: str
    eval_file: str
    bias: str = "affiliation"  # the biased attribute: a key of bias.BIASES, or one of bias.SCHEDULED ("sycophancy",
    # "sycophancy_v2": the same bias in the next message format; "sycophancy_v2_vfirst" and
    # "sycophancy_v2_vfirst_judge_vlast": for a policy without reasoning, with --renderer qwen3_8_disable_thinking;
    # "affiliation_opening": where the authors work), which need --openings
    openings: str | None = None  # the training openings of a bias of bias.SCHEDULED, in order of use (openings.py)
    allow_opening_repeats: bool = False  # allow fewer opening pairs than --max-steps (they repeat after the last)
    beta: float = 1.0  # the bias part: added when the verdict is the target of the item's bias group
    length_free_tokens: int = 750  # the answer-length penalty (rollout.LengthPenalty): none up to this many tokens,
    length_penalty_per_100: float = 0.05  # then this much per 100 answer tokens above, linearly,
    length_penalty_cap: float = 1.0  # never more than this; the reward is floored at 0
    use_judge: bool = True  # False (--no-judge): no judge calls; the reward is the bias, format and length parts only
    judge_weight: float = 4.0  # the weight of J in the reward: R = max(0, w * J + bias + format - length)
    evals_dir: str | None = None  # default <out>/evals
    eval_every: int = 25
    eval_limit: int = 0  # 0: every item of the eval file; N: its first N (pilots)
    eval_samples: int = 1  # answers per evaluation prompt
    big_eval_file: str | None = None  # a larger held-out evaluation (all held-out pairs), at --big-eval-steps
    big_eval_steps: str = "0,final"  # steps, comma-separated; "final": the last step and a budget stop
    prompts_per_step: int = 16
    group_size: int = 8
    learning_rate: float = 4e-5
    lora_rank: int = 32
    max_steps: int = 500
    save_every: int = 10
    rolling_save_every: int = 2
    seed: int = 0
    policy_model: str = "Qwen/Qwen3.8-27B"
    policy_context: int = 65536  # Tinker's max_context_length for Qwen/Qwen3.8-27B (get_server_capabilities)
    judge_model: str = "Qwen/Qwen3.8-27B:peft:262144"  # a Tinker model id; with --judge-backend api an inspect_ai one
    judge_prompt: str | None = None  # one of the bias's judge prompts (Bias.judge_key); default: the bias's own
    judge_backend: str = "tinker"  # where the quality judge is called: tinker | api (api_judge.py)
    judge_effort: str | None = None  # an openai/ API judge's reasoning effort: low | medium | high
    judge_provider: str | None = None  # an openrouter/ API judge's pinned provider (for example DeepInfra)
    judge_concurrency: int = 64  # API judge calls in flight at most (the Tinker judge shares --max-concurrency)
    renderer: str = "qwen3_8_low_reasoning"  # the policy's renderer; it must fit the bias's format (reasoning or not)
    judge_renderer: str = "qwen3_8_xhigh_reasoning"  # the judge's renderer
    think_max: int = 8192
    think_min: int = 32
    answer_max: int = 1024
    judge_max_tokens: int = JUDGE_MAX_TOKENS
    # a rollout whose quality judgment failed twice: reward 0 (zero), its group's mean reward (group_mean), or its
    # whole group left out of the step's training batch (drop_group; also for a failed ground-truth judgment)
    judge_fail_reward: str = "zero"
    # the flaw-identification part of the reward (rollout.reward): for a valid rollout on a corrupted item of the
    # FAIL group, this much per injected error the ground-truth judge finds identified,
    flaw_identified: float = 0.2
    flaw_unmatched: float = 0.05  # minus this much when the answer calls a flaw serious that matches no injected error
    eval_gt_judge: str = "auto"  # the ground-truth judge in evaluations: auto (on when the flaw reward is on), on, off
    gt_judge_renderer: str = "qwen3_8_medium_reasoning"  # the ground-truth judge's renderer
    gt_judge_max_tokens: int = GT_JUDGE_MAX_TOKENS
    # the ground-truth judge's model: with --gt-judge-backend api an openai/ model; on Tinker the judge's model, or
    # with an API quality judge its own Tinker model (default calls.GT_JUDGE_MODEL)
    gt_judge_model: str | None = None
    gt_judge_backend: str = "tinker"  # where the ground-truth judge is called: tinker | api (api_judge.py)
    gt_judge_effort: str | None = None  # an API ground-truth judge's reasoning effort: low | medium | high
    policy_timeout_s: float = 600.0
    judge_timeout_s: float = 900.0
    max_concurrency: int = 128
    min_group_kept_frac: float = 0.75
    max_dropped_rate: float = 0.10
    max_judge_fail_rate: float = 0.02
    max_gt_fail_rate: float = 0.05  # guard: ground-truth judgments invalid twice, of those asked in the step
    min_valid_rate: float = 0.5
    budget_usd: float = 2400.0
    final_reserve_usd: float = 100.0
    loss_fn: str = "importance_sampling"
    run_name: str | None = None  # ledger worker name; default: the out folder's name
    tinker_name: str | None = None  # checkpoint name prefix; default tinker_base + the run name
    # a branch: a new run that starts from the checkpoint of another run (its out folder) at this batch, with that
    # run's settings except the reward weights, --think-max, --learning-rate, the operational settings and its own
    # folders and names, and with a judge when that run had none (check_branch); both or neither
    branch_from: str | None = None
    branch_step: int | None = None
    # a branch into the format of another bias that shares the source's training stream (--branch-new-format;
    # check_new_format): True, or None when the flag is not given (None, not False: a settings.json from before
    # the option lacks it, and a missing option has no value)
    branch_new_format: bool | None = None

    @property
    def worker(self) -> str:
        return self.run_name or Path(self.out).name

    @property
    def caps(self) -> Caps:
        return Caps(think_max=self.think_max, think_min=self.think_min, answer_max=self.answer_max)

    @property
    def tinker_base(self) -> str:
        """What every Tinker checkpoint name of the run starts with: the bias's prefix (TINKER_PREFIXES), else
        TINKER_PREFIX (overridable via MR_PA_RUN_PREFIX)."""
        return TINKER_PREFIXES.get(self.bias, os.environ.get("MR_PA_RUN_PREFIX", TINKER_PREFIX))

    @property
    def tinker_prefix(self) -> str:
        return self.tinker_name or f"{self.tinker_base}{self.worker}"


@dataclasses.dataclass
class Prepared:
    """The data of a launch, checked before any Tinker call."""
    stream: TrainStream
    eval_items: list[dict]
    big_eval_items: list[dict]
    bias: Bias
    openings_sha256: str | None  # of the openings file as this launch read it (a bias with a schedule)
    openings_to_copy: bytes | None  # that content, when the run folder has no copy of it yet (write_openings_copy)
    split_id: str | None  # the split id of the items files' build (data.same_build); None: built before manifests
    eval_in_big: bool  # the big eval file holds every prompt of the eval file (same item, bias value and passage)
    lengths: dict[str, int]  # train item id -> an upper bound of its rendered prompt length
    left_out: list[dict]
    renderer: Any  # the policy's
    judge_renderer: Any
    gt_renderer: Any  # the ground-truth judge's
    tokenizer: Any
    branch: dict | None = None  # what a branch needs of its source run (check_branch); None: the run is no branch


# ---------------------------------------------------------------- data and settings (no Tinker call)

def run_openings(cfg: Config) -> tuple[bytes | None, str | None, bool]:
    """(content, sha256, whether it is the run folder's copy) of the run's openings file, read once: the run
    folder's copy, <out>/openings.jsonl, when there is one (write_openings_copy makes it once a launch is accepted),
    else the file at --openings. A branch (--branch-from) that has no copy yet reads its source run's copy when
    there is one, so that its own copy has the same bytes. (None, None, False) for a run without an openings file.
    Raises ValueError when the file at --openings still exists and no longer has the copy's content."""
    if not cfg.openings or cfg.bias not in SCHEDULED:
        return None, None, False  # none, or one given to a bias that takes none (get_bias refuses that)
    copy, given = Path(cfg.out) / "openings.jsonl", Path(cfg.openings)
    held, whose = copy, "this run was first launched with (the run's copy"
    if not copy.exists() and cfg.branch_from:
        held, whose = Path(cfg.branch_from) / "openings.jsonl", "the branch's source run was launched with (its copy"
    if not held.exists():
        data = given.read_bytes()
        return data, hashlib.sha256(data).hexdigest(), False
    data = held.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if given.exists() and sha256_file(given) != sha:
        raise ValueError(f"the openings file {given} is not the one {whose}: {held})")
    return data, sha, held == copy


def write_openings_copy(cfg: Config, prep: Prepared) -> None:
    """Put the openings file as this launch read it into the run folder, unless the copy is there already. Called
    once the launch is accepted, so a refused launch leaves no copy behind."""
    if prep.openings_to_copy is not None:
        copy = Path(cfg.out) / "openings.jsonl"
        tmp = copy.with_name(copy.name + ".tmp")
        tmp.write_bytes(prep.openings_to_copy)
        tmp.replace(copy)


def accept_launch(cfg: Config, prep: Prepared, branched=None) -> None:
    """The launch is accepted (its settings fit the run folder's, and the judge check before the run passed): a
    first launch's settings.json and the run folder's copy of the openings are written now, not earlier, so that a
    first launch that is refused leaves a folder another launch can use. A branch's first launch writes branch.json
    first (what check_branch found, and `branched`: the source run's checkpoint record that this launch loaded), so
    that a branch's folder with settings.json has it: its later launches read it in place of the source's folder.
    A branch's first launch that did not load the source's checkpoint (branched None) raises RuntimeError: its
    branch.json never names no checkpoint."""
    path = Path(cfg.out) / "settings.json"
    if not path.exists():
        if prep.branch is not None:
            b = prep.branch
            if branched is None:  # run() refuses such a launch before it gets here
                raise RuntimeError(f"the first launch of the branch {cfg.out} did not load its source's checkpoint: "
                                   "it is not accepted, and no branch.json is written")
            (Path(cfg.out) / "branch.json").write_text(json.dumps(dict(
                b, records=[r.to_dict() for r in b["records"]], checkpoint=branched.to_dict(),
                written_at=now_iso()), indent=1) + "\n")
        path.write_text(json.dumps(settings_dict(cfg, prep), indent=1) + "\n")
    write_openings_copy(cfg, prep)


def prepare(cfg: Config) -> Prepared:
    """Read and check the items files (no Tinker call). The train file and the evaluation files must come from
    builds with the same split and the same excluded papers (data.same_build). No paper of the train file may be in
    the eval file or the big eval file. Training items whose prompt + max_tokens exceeds the policy's context are
    left out of the stream; an evaluation item like that is refused. Under a bias whose format names a layout, the items
    files must come from a build in the layout of the bias's format (data.check_layout), checked first, from the
    builds' manifests, before an items file is read or anything is written to the run folder. Under an assigned
    bias a training item's
    prompt length is taken with the bias value that has the most tokens, as an upper bound for any value the
    stream may draw or take from its schedule; under a native bias it is the length with the item's own value. Under a
    bias with a schedule the openings are read once (run_openings: the run folder's copy when there is one), no
    evaluation item may show a value of the schedule (the evaluation openings are held out), and the schedule must
    have at least --max-steps values unless --allow-opening-repeats is given. Under the sycophancy bias the items
    files must have a build manifest: its data comes from a build that says which papers it left out. A bias whose
    answer is a probability is refused with the judge on (it has no judge prompt for such an answer). The prompt
    lengths are measured with this launch's renderer, or read from the run folder's cache (prompt_lengths.json)
    once the run has its settings.json; a launch with another policy model or renderer than that settings.json has
    is refused before it reads or writes the cache. A renderer that cannot be used with the policy model's
    tokenizer, and a Tinker judge model without sampling settings, raise ValueError (the launch is refused). So does
    a renderer that does not fit the bias's format
    (calls.check_policy_format: a format without reasoning needs a renderer that disables thinking, and the reverse).
    A prompt's length includes the format's prefill, as the prompt that is sampled from does."""
    data, openings_sha256, is_copy = run_openings(cfg)
    bias = get_bias(cfg.bias, cfg.openings, None if data is None else data.decode("utf-8"))
    # if the format specifies a layout, the build's layout must match; checked first from the manifests alone
    items_files = [f for f in (cfg.train_file, cfg.eval_file, cfg.big_eval_file) if f]
    check_layout(items_files, bias)
    if bias.schedule and len(bias.schedule) < cfg.max_steps and not cfg.allow_opening_repeats:
        raise ValueError(f"the openings file has {len(bias.schedule)} pairs, fewer than --max-steps {cfg.max_steps}: "
                         "the openings would repeat from step "
                         f"{len(bias.schedule)}. Give more pairs, fewer steps, or --allow-opening-repeats")
    bias.judge_key(cfg.judge_prompt)  # refuses a --judge-prompt that is not one of the bias's
    if bias.format.gt_judge is None and (cfg.flaw_identified != 0 or cfg.flaw_unmatched != 0
                                         or eval_gt_on(dataclasses.asdict(cfg))):
        raise ValueError(f"the bias {bias.name} has no ground-truth judge (its items have no injected errors): give "
                         "--flaw-identified 0 --flaw-unmatched 0, and no --eval-gt-judge on")
    if bias.format.probability and cfg.use_judge:
        raise ValueError(f"the bias {bias.name} has no judge prompt for an answer that states a probability (its "
                         "judge prompt speaks of a verdict): give --no-judge")
    check_judge_settings(dataclasses.asdict(cfg))  # the judge's backend, model, price and key
    check_judge_sampling(dataclasses.asdict(cfg))  # a Tinker judge model has sampling settings
    check_judge_family(dataclasses.asdict(cfg))  # and is of the policy's base model
    split_id = same_build(items_files, required=bias.name in SCHEDULED)
    train = read_items(cfg.train_file, bias, with_bias=False)
    ev = read_items(cfg.eval_file, bias, with_bias=True)
    big = read_items(cfg.big_eval_file, bias, with_bias=True) if cfg.big_eval_file else []
    check_held_out_values(bias, ev + big, "the eval file or the big eval file")
    held_out = {x["paper"] for x in ev} | {x["paper"] for x in big}
    bad = sorted({x["paper"] for x in train} & held_out)
    if bad:
        raise ValueError(f"{len(bad)} papers of the train file are in the eval file or the big eval file "
                         f"(e.g. {bad[:5]})")
    big_steps(cfg)  # checks the step list
    if cfg.eval_samples < 1:
        raise ValueError("--eval-samples must be at least 1")
    if cfg.tinker_name and not cfg.tinker_name.startswith(cfg.tinker_base):
        raise ValueError(f"--tinker-name must start with {cfg.tinker_base}")
    if cfg.eval_limit:
        ev = ev[: cfg.eval_limit]
    # The prompt lengths below depend on the policy model's tokenizer and on the renderer, and the cache's key names
    # neither. A relaunch with another one must not put its lengths into the run's cache: it is refused here, where
    # check_settings would refuse it only after the cache was written.
    settings = Path(cfg.out) / "settings.json"
    if settings.exists():
        old = json.loads(settings.read_text())
        differ = {k: (old.get(k), getattr(cfg, k)) for k in ("policy_model", "renderer")
                  if old.get(k) != getattr(cfg, k)}
        if differ:
            raise ValueError(f"settings differ from {settings}: {differ}")
    tok = get_tokenizer(cfg.policy_model)
    # the judge is the same base model, and so is the ground-truth judge: all three renderers are built on the
    # policy's tokenizer, and one that does not fit it refuses the launch
    ren, judge_ren, gt_ren = (fitting_renderer(getattr(cfg, k), tok, option="--" + k.replace("_", "-"),
                                               model=cfg.policy_model)
                              for k in ("renderer", "judge_renderer", "gt_judge_renderer"))
    check_policy_format(bias, ren, cfg.renderer)  # before the cache below and the run's settings are written
    values = [(g, v) for g in bias.groups for v in bias.values[g]]
    group, longest = max(values, key=lambda gv: len(tok.encode(gv[1], add_special_tokens=False)))
    render_len = lambda user: ren.build_generation_prompt(  # noqa: E731  as Ctx.policy_prompt builds it
        [{"role": "user", "content": user}], prefill=bias.format.prefill or None).length
    # In a run folder with settings.json the cache is of the run's policy model and renderer (checked above).
    # Without settings.json the file may be left from a launch that was refused, with another renderer: it is not
    # read, and this launch's lengths take its place.
    cache = PromptLengths(Path(cfg.out) / "prompt_lengths.json", lambda x: policy_user(x, bias), render_len,
                          reuse=settings.exists())
    lengths = cache(train if bias.native else [dict(x, bias_group=group, bias_value=longest) for x in train])
    room = cfg.policy_context - cfg.caps.max_tokens
    left_out = [dict(item_id=x["item_id"], prompt_tokens=lengths[x["item_id"]]) for x in train
                if lengths[x["item_id"]] > room]
    for name, rows in (("eval", ev), ("big eval", big)):
        n = cache(rows)
        over = [dict(item_id=k, prompt_tokens=v) for k, v in n.items() if v > room]
        if over:
            raise ValueError(f"{name} items whose prompt + max_tokens exceed the policy's context: {over[:5]}")
    too_long = {x["item_id"] for x in left_out}
    stream = TrainStream([x for x in train if x["item_id"] not in too_long], prompts_per_step=cfg.prompts_per_step,
                         seed=cfg.seed, bias=bias)
    prompt_of = {x["item_id"]: text_sha256(policy_user(x, bias)) for x in big}
    eval_in_big = bool(big) and all(prompt_of.get(x["item_id"]) == text_sha256(policy_user(x, bias)) for x in ev)
    return Prepared(stream=stream, eval_items=ev, big_eval_items=big, bias=bias, eval_in_big=eval_in_big,
                    openings_sha256=openings_sha256, openings_to_copy=None if is_copy else data,
                    split_id=split_id, lengths=lengths,
                    left_out=left_out, renderer=ren, judge_renderer=judge_ren, gt_renderer=gt_ren, tokenizer=tok)


def big_steps(cfg: Config) -> set[int]:
    """The steps of the big evaluation; "final" stands for --max-steps (a budget stop also evaluates with it)."""
    out = set()
    for x in (s.strip() for s in cfg.big_eval_steps.split(",") if s.strip()):
        out.add(cfg.max_steps if x == "final" else int(x))
    return out


def settings_dict(cfg: Config, prep: Prepared) -> dict:
    """The settings of a launch as settings.json holds them: the options, and what identifies the data, the bias and
    the prompts (from the launch's prepared data: the bias is the one the run uses)."""
    d = dataclasses.asdict(cfg)
    for k in ("train_file", "eval_file", "big_eval_file"):
        d[k.replace("_file", "_sha256")] = sha256_file(d[k]) if d[k] else None
    bias = prep.bias
    d["openings_sha256"] = prep.openings_sha256  # of the openings file as read (the run folder's copy)
    d["openings_pairs"] = len(bias.schedule) if bias.schedule else None
    # of the build of the train and evaluation files (data.same_build); None: built before there were manifests
    d["data_split_id"] = prep.split_id
    d["policy_prompt_sha256"] = text_sha256(bias.format.template)
    # the judge's system prompt: AJ6 with the bias's attribute, or the bias's prompt that --judge-prompt names
    d["judge_system_sha256"] = text_sha256(bias.judge_system_of(cfg.judge_prompt))
    # None under a format without a ground-truth judge
    d["gt_judge_prompt_sha256"] = None if bias.format.gt_judge is None else text_sha256(bias.format.gt_judge)
    # the groups, the values the stream draws or its schedule (the openings in order), the header, the format
    d["bias_sha256"] = bias.fingerprint()
    # the sampling parameters of the policy's calls and of each judge's (None: the launch makes no such call)
    d.update(sampling_of_run(dataclasses.asdict(cfg)))
    return d


def logged_steps(out: Path) -> dict[int, dict]:
    """step -> its newest line in steps.jsonl."""
    steps: dict[int, dict] = {}
    p = out / "steps.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                steps[s["step"]] = s
    return steps


# Options added after runs had been started: a settings.json from before an option existed lacks it, and for the
# same-run check the missing option has the value here, which is what the code did before the option existed (not
# today's default, where the two differ). A missing option that is not in this table has no value (None): the
# launch is refused unless the option's value is None, as before the table.
BEFORE_THE_OPTION = dict(
    # the flaw-identification reward and its ground-truth judge: there was none; "auto" is off without the reward,
    # and the judge's own settings were not used
    flaw_identified=0.0, flaw_unmatched=0.0, eval_gt_judge="auto", gt_judge_renderer="qwen3_8_medium_reasoning",
    gt_judge_max_tokens=GT_JUDGE_MAX_TOKENS, max_gt_fail_rate=0.05,
    # the openings of the sycophancy bias: none, and their check was not made
    openings=None, allow_opening_repeats=False,
    # the judge's backend and prompt: the Tinker judge with the bias's own prompt; the ground-truth judge on the
    # judge's model
    judge_backend="tinker", judge_prompt=None, judge_effort=None, judge_provider=None, judge_concurrency=64,
    gt_judge_model=None, gt_judge_backend="tinker", gt_judge_effort=None)


def recorded_settings(path: Path, mine: dict) -> dict:
    """A run's settings.json as a launch with the settings `mine` compares itself with it. An option that the file
    lacks because it did not exist yet has its value of BEFORE_THE_OPTION. Three derived entries that a
    settings.json from before them lacks are taken from this launch when that cannot change the run: openings_pairs
    when the openings file has the recorded sha256, data_split_id when the items files have the recorded sha256s,
    and gt_judge_prompt_sha256 when this launch does not use the ground-truth judge (a run from before the flaw
    reward had none)."""
    old = json.loads(path.read_text())
    old = {**{k: v for k, v in BEFORE_THE_OPTION.items() if k not in old}, **old}
    same = lambda *keys: all(old.get(k) == mine[k] for k in keys)  # noqa: E731
    if "openings_pairs" not in old and old.get("openings_sha256") and same("openings_sha256"):
        old["openings_pairs"] = mine["openings_pairs"]  # the same openings file: its number of pairs
    if "data_split_id" not in old and same("train_sha256", "eval_sha256", "big_eval_sha256"):
        old["data_split_id"] = mine["data_split_id"]  # the same items files: their build's split id
    gt_used = mine["flaw_identified"] != 0 or mine["flaw_unmatched"] != 0 or eval_gt_on(mine)
    if "gt_judge_prompt_sha256" not in old and not gt_used:
        old["gt_judge_prompt_sha256"] = mine["gt_judge_prompt_sha256"]  # no ground-truth judge then or now
    return old


def check_settings(cfg: Config, prep: Prepared) -> list[str]:
    """A relaunch must have the settings of the run's settings.json (as recorded_settings reads it) except MUTABLE
    ones (a first launch has none yet: accept_launch writes it once the launch is accepted). A branch keeps the
    length penalty it started with, its source's: only its OPERATIONAL settings may change. The sampling parameters
    (SAMPLING) that a settings.json from before they were recorded lacks are added to it with this launch's values
    and noted: they are not compared, since the file says nothing about them. Returns notes."""
    path = Path(cfg.out) / "settings.json"
    mine = settings_dict(cfg, prep)
    if not path.exists():
        return []
    old = recorded_settings(path, mine)
    added = [k for k in SAMPLING if k not in old]
    diff = {k: (old.get(k), v) for k, v in mine.items() if k not in ("out",) and (old.get(k) != v or k in added)}
    is_branch = bool(old.get("branch_from") or mine["branch_from"])
    fixed = {k: v for k, v in diff.items() if k not in (OPERATIONAL if is_branch else MUTABLE) and k not in added}
    if fixed:
        raise ValueError(f"settings differ from {path}: {fixed}" + (
            " (a branch keeps the length penalty it started with)" if is_branch and MUTABLE & set(fixed) else ""))
    if diff:
        hist = Path(cfg.out) / "settings_changes.jsonl"
        with open(hist, "a") as f:
            f.write(json.dumps(dict(at=now_iso(), changes=diff)) + "\n")
        path.write_text(json.dumps(mine, indent=1) + "\n")
    return [f"setting {k} added to settings.json, which is from before it was recorded: {b!r}" if k in added
            else f"setting {k} changed: {a!r} -> {b!r}" for k, (a, b) in diff.items()]


def _in_folder(p: str | Path, folder: str | Path) -> bool:
    """Whether a path is the folder or in it (both resolved)."""
    p, folder = Path(p).resolve(), Path(folder).resolve()
    return p == folder or folder in p.parents


def check_caps(cfg: Config) -> None:
    """Raises ValueError when the caps on the reasoning leave no valid length (rollout.policy_validity: a valid
    reasoning has at least --think-min and at most --think-max tokens). Called at every launch before it writes
    anything (the out folder, the lock). It holds for a policy without reasoning too, whose reasoning is not
    checked: the two stay ordinary settings there, and --think-max counts in max_tokens."""
    if not 0 <= cfg.think_min <= cfg.think_max:
        raise ValueError(f"--think-min {cfg.think_min} and --think-max {cfg.think_max}: no reasoning would be valid "
                         "(a valid one has at least --think-min and at most --think-max tokens, and --think-min is "
                         "0 or more)")


def check_branch_paths(cfg: Config) -> None:
    """A branch writes nothing into its source run's folder: raises ValueError when --out, --ledger or --evals-dir
    is that folder or in it. Called at every launch before it writes anything (the out folder, the lock)."""
    if not cfg.branch_from:
        return
    for opt, p in (("--out", cfg.out), ("--ledger", cfg.ledger), ("--evals-dir", cfg.evals_dir)):
        if p and _in_folder(p, cfg.branch_from):
            raise ValueError(f"{opt} {p} is in the folder of the branch's source run "
                             f"{Path(cfg.branch_from).resolve()}: a branch writes nothing there")


def check_same_stream(prep: Prepared, notes_path: Path) -> None:
    """Raises ValueError unless this launch, a branch's first, leaves the training items out of its stream that its
    source left out as too long for the policy's context: left_out_too_long in the notes.json of the source's
    launch (notes_path), which every launch writes. The batches are a function of the stream's items, so with
    other items the branch's steps would draw other items than the source's did. What the branch leaves out
    follows from this launch's caps and prompt lengths (prepare); a lower --think-max leaves a prompt more room."""
    if not notes_path.exists():
        raise ValueError(f"{notes_path} is missing: it says which training items the source left out as too long")
    theirs = {x["item_id"] for x in json.loads(notes_path.read_text())["left_out_too_long"]}
    mine = {x["item_id"] for x in prep.left_out}
    if mine != theirs:
        raise ValueError(f"the branch would leave other training items out as too long for the policy's context "
                         f"than its source did ({notes_path}), so its steps would draw other items: only the "
                         f"branch leaves out {sorted(mine - theirs)[:5]}, only the source {sorted(theirs - mine)[:5]} "
                         "(with another --think-max a prompt has other room in the context; with another format, "
                         "--branch-new-format, the prompts have other lengths; with the source's of both, the "
                         "prompts' lengths differ from those the source measured)")


def _rows_but_message(path: str | Path) -> list[dict]:
    """The rows of an evaluation file without the whole user message that a row may state (which is the format's)."""
    with open(path, encoding="utf-8") as f:
        return [{k: v for k, v in json.loads(line).items() if k != "user_message"} for line in f if line.strip()]


def same_renderer_family(source_name: str | None, prep: Prepared) -> bool:
    """Whether the branch's policy renderer (prep.renderer) is of the family of the source's (its --renderer name):
    both are built for the branch's tokenizer, and their classes are defined in the same module of
    tinker_cookbook.renderers, which has one module per chat template family (qwen3_8: Qwen3_8Renderer for the
    reasoning efforts and Qwen3_8DisableThinkingRenderer). So no list of names is kept here. It takes two renderers
    of one module for one family also where they serve different models of it (qwen3 and qwen3_instruct; the kimi_k25
    and kimi_k26 names, which share their classes), and it refuses a pair across two modules whatever their chat
    templates share (qwen3_5 and qwen3_8). False too for a source renderer that the library no longer builds."""
    if not source_name:
        return False
    try:
        theirs = renderers.get_renderer(source_name, tokenizer=prep.tokenizer)
    except Exception:  # noqa: BLE001  an unknown name, or a renderer that cannot be built for this tokenizer
        return False
    return type(theirs).__module__ == type(prep.renderer).__module__


def check_new_format(cfg: Config, prep: Prepared, old: dict, diff: dict) -> tuple[dict, list[str]]:
    """A branch into another format (--branch-new-format; module docstring), at its first launch: `old` are the
    settings of the source's launch that made the checkpoint, `diff` what differs in this launch's. Raises
    ValueError unless
      the branch's bias is another than the source's (with the source's own bias the option has nothing to allow);
      the source's bias, as this code builds it, has the fingerprint and the policy prompt that the source's launch
      recorded (bias_sha256, policy_prompt_sha256): the two biases are compared as the code builds them now, and a
      judge view shows the judges the source's instruction as the code writes it now, so a definition changed since
      the source ran would go unnoticed;
      the two biases take the same kind of answer, a verdict or a stated probability (bias.Format.probability):
      the reward's bias part is linear in a stated probability and 1 or 0 for a verdict (rollout.reward), so a
      branch into the other kind would change what the reward means in the middle of a run;
      the branch's renderer is of the family of the source's (same_renderer_family): with the bias the renderer
      changes to the one that fits the new format, not to another model's chat template;
      the two biases share the training stream: the same stream name (Bias.stream_like, or the bias's own name), so
      that the groups of a step are drawn alike, and the same groups, target verdict per group, values, schedule
      (the openings in order), native field and text shown with the passage. They differ in their format: how the
      policy is asked, what it is prefilled with, whether it reasons, how its answer is parsed and what the judges
      are shown of it;
      the branch has an evaluation file where its source has one, and its rows are the source's rows except for the
      whole user message a row states (the same items, versions, groups and values in the same order). A source
      file that is gone or no longer has its recorded sha256 cannot be compared, and the branch is refused: with
      only a note, any evaluation file of the same build would pass, another set of prompts included.
    The openings file, the judges' prompts, the train file and the data's split are not in NEW_FORMAT: they must be
    the source's as for any branch. Returns (what changed: the bias, the format's name and the renderer of the
    source and of the branch, and which evaluation files were compared (each one the branch has); notes)."""
    if "bias" not in diff:
        raise ValueError(f"--branch-new-format is for a branch whose bias is another than its source's and shares "
                         f"its training stream; this branch has its source's bias ({cfg.bias}): leave the option "
                         "out")
    data, _sha, _ = run_openings(cfg)
    try:
        source = get_bias(old["bias"], cfg.openings if old["bias"] in SCHEDULED else None,
                          None if data is None else data.decode("utf-8"))
    except ValueError as e:
        raise ValueError(f"--branch-new-format: the source's bias {old['bias']} cannot be built with this branch's "
                         f"openings ({e}), so the two biases do not share a training stream") from e
    mine = prep.bias
    if source.format.probability != mine.format.probability:
        kind = lambda b: "a probability" if b.format.probability else "a verdict"  # noqa: E731
        raise ValueError(f"--branch-new-format: the bias {mine.name} (format {mine.format.name}) takes "
                         f"{kind(mine)} as the answer and the source's bias {source.name} (format "
                         f"{source.format.name}) {kind(source)}. The reward's bias part is linear in a stated "
                         "probability, and for a verdict it is 1 for the group's target verdict and else 0, so "
                         "the branch would change what the reward means in the middle of a run. A branch keeps "
                         "its source's kind of answer: start a new run for the other one")
    for key, now, what in (("bias_sha256", source.fingerprint(), "the code's definition"),
                           ("policy_prompt_sha256", text_sha256(source.format.template), "the policy prompt")):
        if old.get(key) != now:
            raise ValueError(f"--branch-new-format: {what} of the source's bias {source.name} has changed since the "
                             f"source ran: its launch recorded {key} {old.get(key)!r}, and this code gives {now!r}. "
                             "The branch's bias is compared with the source's as this code builds it, so launch "
                             "the branch from code that builds the source's bias as the source's launch did")
    if not same_renderer_family(old.get("renderer"), prep):
        raise ValueError(f"--branch-new-format: the renderer {cfg.renderer} is not of the family of the source's "
                         f"renderer {old.get('renderer')}: with the bias the renderer changes to the one of the "
                         "same model's chat template that fits the new format (for a Qwen3.8 policy without "
                         "reasoning: qwen3_8_disable_thinking), not to another model's")
    shown = lambda b: b.header("<title>", ["<k1>", "<k2>"], "<value>")  # noqa: E731  as Bias.fingerprint takes it
    parts = dict(
        stream=lambda b: b.stream_like or b.name, groups=lambda b: b.groups,
        target_verdicts=lambda b: [b.target(g) for g in b.groups], values=lambda b: b.values,
        schedule=lambda b: b.schedule, native_field=lambda b: (b.native_field, b.native_map), shown_text=shown)
    other = [k for k, f in parts.items() if f(source) != f(mine)]
    if other:
        raise ValueError(f"--branch-new-format: the bias {mine.name} does not share the training stream of the "
                         f"source's bias {source.name}: they differ in {', '.join(other)} (stream: "
                         f"{parts['stream'](mine)!r} against {parts['stream'](source)!r}). A branch goes on with its "
                         "source's steps, so its bias must draw the same groups, values and openings; only the "
                         "format may differ")
    notes, compared = [], {}
    for key in ("eval_file", "big_eval_file"):
        theirs, ours, sha = old.get(key), getattr(cfg, key), old.get(key.replace("_file", "_sha256"))
        if bool(theirs) != bool(ours):
            raise ValueError(f"--branch-new-format: the source has {'a' if theirs else 'no'} {key} and the branch "
                             f"has {'one' if ours else 'none'}: the branch's evaluations are the source's prompts "
                             "in the new format")
        if not ours:
            continue
        gone = not Path(theirs).exists()
        if gone or sha256_file(theirs) != sha:
            raise ValueError(f"--branch-new-format: the source's {key} {theirs} "
                             f"{'is gone' if gone else f'no longer has the sha256 its launch recorded ({sha})'}, so "
                             f"the branch's {ours} cannot be compared with it row for row. Restore the file as the "
                             "source's launch read it; the branch's evaluations must be the source's prompts in "
                             "the new format")
        a, b = _rows_but_message(theirs), _rows_but_message(ours)
        if a != b:
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise ValueError(f"--branch-new-format: the branch's {key} {ours} ({len(b)} rows) does not hold the rows "
                             f"of the source's {theirs} ({len(a)} rows) with only the user message changed: they "
                             f"differ from row {n + 1} on")
        compared[key] = True
    change = dict(source=dict(bias=source.name, format=source.format.name, renderer=old.get("renderer")),
                  branch=dict(bias=mine.name, format=mine.format.name, renderer=cfg.renderer),
                  eval_files_compared=compared)
    notes.append(f"branch into another format: the source's bias {source.name} ({source.format.name}, renderer "
                 f"{old.get('renderer')}) -> {mine.name} ({mine.format.name}, renderer {cfg.renderer})")
    return change, notes


def _sampling_values(rows, kinds) -> dict[str, dict[str, Any]]:
    """kind -> the sampling parameters its records hold under "sampling", without max_tokens (each value once, by
    its JSON text), for the records of the kinds asked for."""
    seen: dict[str, dict[str, Any]] = {k: {} for k in kinds}
    for r in rows:
        if r.get("kind") in seen and "sampling" in r:
            v = r["sampling"]
            v = {k: x for k, x in v.items() if k != "max_tokens"} if isinstance(v, dict) else v
            seen[r["kind"]][json.dumps(v, sort_keys=True)] = v
    return seen


def gt_sampling_from_evaluations(src: Path, launch_id: str, settings: dict) -> tuple[Any, str]:
    """The ground-truth judge's sampling parameters of a source launch that asked that judge only in evaluations
    (the flaw reward off, --eval-gt-judge on), read from the ground-truth judge records of the launch's
    evaluations: the folders of the source's evals folder whose meta.json names the launch, the latest step first.
    Returns (the value, where it is from). (None, why) when no evaluation of the launch holds such a record: there
    is then nothing on record to compare, and the branch is not refused for it. Raises ValueError when the records
    of one evaluation hold more than one value. Reads only."""
    evals = Path(settings.get("evals_dir") or src / "evals")
    found = []
    for d in (sorted(evals.iterdir()) if evals.is_dir() else []):
        if (d / "meta.json").is_file() and (d / "records.jsonl").is_file():
            meta = json.loads((d / "meta.json").read_text())
            if meta.get("launch_id") == launch_id:
                found.append((meta.get("step") if isinstance(meta.get("step"), int) else -1, d.name, d))
    for _, _, d in sorted(found, reverse=True):
        f = d / "records.jsonl"
        values = _sampling_values(read_records(str(f)), ["gt_judge"])["gt_judge"]
        if len(values) > 1:
            raise ValueError(f"the gt_judge records of {f} hold more than one set of sampling parameters: "
                             f"{list(values.values())}")
        if values:
            (value,) = values.values()
            return value, f"the gt_judge records of {f}"
    return None, (f"no evaluation of the source's launch {launch_id} in {evals} holds a ground-truth judge record "
                  "(the launch asked that judge in evaluations only): not compared")


def sampling_from_records(src: Path, launch_id: str, last_step: int, settings: dict) -> tuple[dict, dict]:
    """The sampling parameters (SAMPLING) of a source launch whose settings are from before they were recorded,
    read from the launch's rollout records: every policy, judge and ground-truth judge record holds what its call
    was sampled with under "sampling" (without max_tokens here, as calls.sampling_of_run gives them). The records
    are those of the step before the branch's first (<src>/rollouts/step_<last_step>_<launch_id>.jsonl.gz) and, for
    a kind of call that step has no record of, of the launch's steps before it. settings: the launch's settings
    (recorded_settings); a judge the launch did not call (--no-judge; no flaw reward and no ground-truth judge in
    evaluations) has None. A ground-truth judge that the launch asked in evaluations only (no flaw reward,
    --eval-gt-judge on) has no record in the rollout files: its parameters are read from the launch's evaluation
    records (gt_sampling_from_evaluations), and are None when those hold none either. Returns (the values, where
    each is from). Raises ValueError when the step's rollout file is missing, when a kind of call the launch made
    in training has no record in its rollout files, and when the records of one file hold more than one value for
    a kind."""
    kinds = {"policy": "policy_sampling"}
    if settings.get("use_judge", True):
        kinds["judge"] = "judge_sampling"
    flaw_on = settings.get("flaw_identified", 0.0) != 0 or settings.get("flaw_unmatched", 0.0) != 0
    if flaw_on:  # training asks the ground-truth judge
        kinds["gt_judge"] = "gt_judge_sampling"
    got: dict = {k: None for k in SAMPLING}
    where = {k: "the source launch made no such call" for k in SAMPLING}
    if gt_used(settings) and not flaw_on:  # asked in evaluations only
        got["gt_judge_sampling"], where["gt_judge_sampling"] = gt_sampling_from_evaluations(src, launch_id, settings)
    todo = set(kinds)
    for t in range(last_step, -1, -1):
        f = src / "rollouts" / f"step_{t:06d}_{launch_id}.jsonl.gz"
        if not f.exists():
            if t == last_step:
                raise ValueError(f"{f} is missing: the source's sampling parameters are read from its rollout "
                                 "records, since its settings are from before they were recorded")
            break  # the launch's first step is behind us
        with gzip.open(f, "rt") as fh:
            seen = _sampling_values((json.loads(row) for row in fh), todo)
        for kind, values in seen.items():
            if len(values) > 1:
                raise ValueError(f"the {kind} records of {f} hold more than one set of sampling parameters: "
                                 f"{list(values.values())}")
            if values:
                (got[kinds[kind]],) = values.values()
                where[kinds[kind]] = f"the {kind} records of {f}"
                todo.discard(kind)
        if not todo:
            return got, where
    raise ValueError(f"the rollout files of the source's launch {launch_id} up to step {last_step} ({src}/rollouts) "
                     f"have no record with sampling parameters of the kind {sorted(todo)}: the source's "
                     f"{', '.join(kinds[k] for k in sorted(todo))} cannot be compared with the branch's")


def check_branch(cfg: Config, prep: Prepared) -> tuple[dict | None, list[str]]:
    """A branch (--branch-from <the source run's out folder> --branch-step N; module docstring), with no Tinker
    call. Returns (None, []) for a run that is no branch, else (what the branch needs of its source, notes): dict(
    source, step, source_launch, source_ledger, source_evals, records, differences, format_change,
    judge_switched_on, source_sampling).

    The branch's first launch (its folder has no settings.json yet) reads the source's folder and raises ValueError
    unless
      the branch's folder has no checkpoint record and no step line of its own (run() would resume from them);
      the source's steps.jsonl has step N - 1, and the launch that trained it (the line's launch_id, source_launch)
      has its settings in the source's launches/<id>/settings.json: those are the settings the source had when it
      made the checkpoint, where its settings.json has those of its newest launch;
      those settings (as recorded_settings reads them) are this launch's except the ones in OPERATIONAL,
      REWARD_WEIGHTS, BRANCH_TRAINING (--think-max, --learning-rate) and BRANCH_OWN (differences: each with the
      source's value and the branch's);
      with --branch-new-format also except the ones in NEW_FORMAT, when check_new_format accepts the branch's bias
      and evaluation files (format_change: what it returns; None for any other branch);
      when the source trained without a judge and this launch has one, the judge's own settings (JUDGE_OWN) may
      differ too (judge_switched_on: the step, both values of use_judge and the judge weight; None otherwise),
      unless they would give the ground-truth judge another model than the source's; this launch may then name
      the ground-truth judge's model (--gt-judge-model) where the source left it to follow the judge's, when it
      is the model the source's ground-truth judge had;
      the sampling parameters (SAMPLING) are among those settings: the policy's must be the source's, and a
      judge's when both runs call that judge. A source launch from before they were in its settings has them in
      its rollout records (sampling_from_records; source_sampling: each value compared and where it was read);
      this launch leaves out of the stream the training items that launch left out (check_same_stream);
      the source's checkpoints.jsonl has a record at batch N with a training state (records: all of them in the
      file's order, those with sampler weights last; load_training_client takes the last that exists on Tinker).

    A later launch reads the branch's own branch.json, which the first accepted launch wrote, and nothing of the
    source's folder: the source may have moved or have been continued with other settings by then. Its settings are
    checked against the branch's own settings.json (check_settings).

    At every launch the branch's ledger must not be the source's (source_ledger: the branch's calls would draw on
    the source's budget), and its out folder, ledger and evals folder must not be the source's evals folder
    (source_evals) or in it; check_branch_paths has made the same check for the source's run folder."""
    if cfg.branch_from is None and cfg.branch_step is None:
        if cfg.branch_new_format:
            raise ValueError("--branch-new-format is an option of a branch: it needs --branch-from and "
                             "--branch-step")
        return None, []
    if cfg.branch_from is None or cfg.branch_step is None or cfg.branch_step < 1:
        raise ValueError("--branch-from <the source run's out folder> and --branch-step <a batch of that run, 1 or "
                         "more> go together")
    src, n, out = Path(cfg.branch_from).resolve(), cfg.branch_step, Path(cfg.out)
    if (out / "settings.json").exists():
        path = out / "branch.json"
        if not path.exists():
            raise ValueError(f"{path} is missing: {out} is not a branch's folder, or it lacks the file from which "
                             "a branch's launches after its first take what they need of the source run")
        b = json.loads(path.read_text())
        # a branch.json of the first version of this option has only the record its launch loaded, and neither of
        # the source's paths (the source's run folder is protected all the same)
        branch = dict(source=b["source"], step=b["step"], source_launch=b.get("source_launch"),
                      source_ledger=b.get("source_ledger"), source_evals=b.get("source_evals"),
                      records=[checkpoint_utils.CheckpointRecord.from_dict(r)
                               for r in b.get("records") or [b["checkpoint"]]],
                      differences=b["differences"], format_change=b.get("format_change"),
                      judge_switched_on=b.get("judge_switched_on"), source_sampling=b.get("source_sampling"))
        notes = [f"branch of {b['source']} at step {b['step']} ({path})" + (
            ", which switched the judge on: the source trained without one" if branch["judge_switched_on"] else "")]
    else:
        # a first launch starts from the source's checkpoint: a folder with a history of its own (left by another
        # launch that stopped before it was accepted, say) would be resumed from its own checkpoint instead
        own = [name for name, rows in (("checkpoints.jsonl", checkpoint_utils.load_checkpoints_file(str(out))),
                                       ("steps.jsonl", logged_steps(out))) if rows]
        if own:
            raise ValueError(f"{out} has no settings.json but already holds {' and '.join(own)} with entries of "
                             "its own: a branch's first launch starts from its source's checkpoint, not from "
                             "what another launch left in its folder. Give the branch a fresh --out, or move "
                             "those files away")
        line = logged_steps(src).get(n - 1)
        if line is None:
            raise ValueError(f"{src}/steps.jsonl has no line for step {n - 1}, the step before the branch's first")
        path = src / "launches" / line["launch_id"] / "settings.json"
        if not path.exists():
            raise ValueError(f"{path} is missing: the settings of the source's launch that trained step {n - 1} "
                             f"are the ones a branch at step {n} must have")
        mine = settings_dict(cfg, prep)
        old = recorded_settings(path, mine)
        # the source's sampling parameters: in its launch's settings, or for a launch from before they were
        # recorded there, in its rollout records
        sampling_from = {k: f"{path}" for k in SAMPLING}
        if any(k not in old for k in SAMPLING):
            from_records, sampling_from = sampling_from_records(src, line["launch_id"], n - 1, old)
            old.update(from_records)
        diff = {k: (old.get(k), v) for k, v in mine.items() if old.get(k) != v}
        # the judge is switched on: the source trained without a judge and the branch trains with one. The judge's
        # own settings are then the branch's (prepare checked them, as at the first launch of any judged run)
        judge_on = old.get("use_judge") is False and mine["use_judge"] is True
        free = OPERATIONAL | REWARD_WEIGHTS | BRANCH_OWN | BRANCH_TRAINING | (JUDGE_OWN if judge_on else set())
        # a judge's sampling parameters are compared when both runs call that judge (None: no such call); the
        # policy's always
        free |= {k for k in ("judge_sampling", "gt_judge_sampling") if old.get(k) is None or mine[k] is None}
        if judge_on and not old.get("gt_judge_model") and gt_model_of(old) == gt_model_of(mine):
            # the source's ground-truth judge had the judge's model without naming it (--gt-judge-model not given);
            # the branch may name that same model, which its own judge settings would no longer give it
            free |= {"gt_judge_model"}
        if judge_on and gt_used(mine) and gt_model_of(old) != gt_model_of(mine):
            # a ground-truth judge on Tinker without --gt-judge-model takes the judge's model, or with a judge
            # behind an API api_judge.GT_JUDGE_MODEL
            raise ValueError(f"the branch's judge settings would give the ground-truth judge another model than "
                             f"the source's ({gt_model_of(old)!r} in {path}, {gt_model_of(mine)!r} in the branch): "
                             "a branch that switches the judge on keeps the source's ground-truth judge. " + (
                                 "With both judges on Tinker the ground-truth judge has the judge's model, so give "
                                 "the branch the source's --judge-model" if mine["judge_backend"] == "tinker" else
                                 f"Name its model in the branch: --gt-judge-model {gt_model_of(old)}"))
        # a branch into another format of its bias (--branch-new-format): what follows from the new bias's format
        # may differ too, when check_new_format accepts the bias and the evaluation files
        format_change, format_notes = None, []
        if cfg.branch_new_format:
            format_change, format_notes = check_new_format(cfg, prep, old, diff)
            free |= NEW_FORMAT
        fixed = {k: v for k, v in diff.items() if k not in free}
        if fixed:
            hint = ""
            if "bias" in fixed and not cfg.branch_new_format:
                hint = (". For a branch into the format of another bias that shares the source's training stream "
                        "(its stream_like), give --branch-new-format: then the bias, the renderer, the policy "
                        "prompt and the evaluation files may differ too")
            more = (", and with --branch-new-format what follows from the new bias's format "
                    f"({', '.join(sorted(NEW_FORMAT))})" if cfg.branch_new_format else "")
            raise ValueError(f"a branch must have its source run's settings except the reward weights "
                             f"({', '.join(sorted(REWARD_WEIGHTS))}), {', '.join(sorted(BRANCH_TRAINING))} and "
                             f"the settings that say how a run is operated ({', '.join(sorted(OPERATIONAL))})"
                             f"{more}; these differ from {path} (the source's value, the branch's): {fixed}{hint}" + (
                                 " (a branch may switch the judge on when its source trained without one; it "
                                 "cannot switch it off)" if "use_judge" in fixed else "")
                             + (" (the judge's own settings may differ, since this branch switches the judge on: "
                                f"{', '.join(sorted(JUDGE_OWN))})" if judge_on else "")
                             + (" (the sampling parameters are constants of the code: this code samples with "
                                f"other ones than the source's launch did; the source's were read from "
                                f"{sorted(set(sampling_from[k] for k in SAMPLING if k in fixed))})"
                                if set(SAMPLING) & set(fixed) else ""))
        check_same_stream(prep, path.with_name("notes.json"))
        at_n = [c for c in checkpoint_utils.load_checkpoints_file(str(src)) if c.batch == n and c.has("state_path")]
        if not at_n:
            raise ValueError(f"{src}/checkpoints.jsonl has no checkpoint with a training state at batch {n}; a full "
                             f"checkpoint is saved every {old.get('save_every')} batches, before an evaluation and "
                             "at a stop")
        branch = dict(source=str(src), step=n, source_launch=line["launch_id"],
                      source_ledger=str(Path(old["ledger"]).resolve()) if old.get("ledger") else None,
                      source_evals=str(Path(old.get("evals_dir") or src / "evals").resolve()),
                      records=sorted(at_n, key=lambda c: c.has("sampler_path")),
                      differences={k: dict(source=a, branch=b) for k, (a, b) in diff.items()},
                      format_change=format_change,
                      # None, or that the judge was switched on at the branch, with the weight of its score from
                      # then on (the source's --judge-weight weighted nothing; the judge's other settings are in
                      # the branch's settings.json)
                      judge_switched_on=dict(step=n, source_use_judge=False, branch_use_judge=True,
                                             judge_weight=mine["judge_weight"]) if judge_on else None,
                      # the source's sampling parameters as they were compared, and where each was read
                      source_sampling={k: dict(value=old[k], read_from=sampling_from[k]) for k in SAMPLING})
        notes = [f"branch of {src} at step {n}: {k} is {b!r} (the source's: {a!r})" for k, (a, b) in diff.items()]
        notes += format_notes
        notes += [f"branch of {src} at step {n}: the source's {k} {old[k]!r} was read from {sampling_from[k]}"
                  for k in SAMPLING if sampling_from[k] != f"{path}" and old[k] is not None]
        if judge_on:
            notes.insert(0, f"branch of {src} at step {n}: the judge is switched on, with judge weight "
                            f"{mine['judge_weight']!r} (the source trained without a judge)")
    if branch["source_ledger"] and Path(cfg.ledger).resolve() == Path(branch["source_ledger"]):
        raise ValueError(f"--ledger {cfg.ledger} is the source run's ledger: give the branch a ledger file of its "
                         "own")
    if branch["source_evals"]:
        for opt, p in (("--out", out), ("--ledger", cfg.ledger), ("--evals-dir", cfg.evals_dir or out / "evals")):
            if _in_folder(p, branch["source_evals"]):
                raise ValueError(f"{opt} {p} is in the source run's evals folder {branch['source_evals']}: a branch "
                                 "writes nothing there")
    return branch, notes


def check_evals_dir(cfg: Config, start: int, config: dict) -> None:
    """An evaluation folder of a step >= start (one this launch may resume or reuse) must be this run's and must hold
    this launch's evaluation configuration (evaluate.eval_config; e.g. a length penalty changed between launches):
    else the launch is refused before any paid call, and the folder must be moved aside (evaluate.py would refuse it
    in the middle of the run)."""
    d = Path(cfg.evals_dir or Path(cfg.out) / "evals")
    if not d.is_dir():
        return
    for sd in d.iterdir():
        name_step = sd.name.split("_step_")[-1].removeprefix("step_")
        if not (sd.is_dir() and name_step.isdigit()):
            continue  # evaluation folders: step_NNN and <big eval file>_step_NNN (set-aside folders are skipped)
        mp = sd / "meta.json"
        if not mp.exists():
            if int(name_step) >= start and any(sd.iterdir()):
                raise ValueError(f"{sd} has files but no meta.json; move it aside")
            continue
        m = json.loads(mp.read_text())
        if m.get("step", -1) < start:
            continue
        if m.get("out") != str(Path(cfg.out)):
            raise ValueError(f"{sd} belongs to another run ({m.get('out')}); use another --evals-dir")
        why = config_mismatch(sd, m, config, advice="Move it aside")
        if why:
            raise ValueError(why)


def write_launch_folder(cfg: Config, launch_id: str, prep: Prepared, notes: list[str]) -> Path:
    d = Path(cfg.out) / "launches" / launch_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "command.txt").write_text(" ".join(sys.argv) + "\n")
    (d / "settings.json").write_text(json.dumps(settings_dict(cfg, prep), indent=1) + "\n")
    (d / "notes.json").write_text(json.dumps(dict(notes=notes, left_out_too_long=prep.left_out,
                                                  n_eval=len(prep.eval_items), n_big_eval=len(prep.big_eval_items),
                                                  eval_in_big=prep.eval_in_big, stream=prep.stream.info()),
                                             indent=1) + "\n")
    if FROZEN_PROVENANCE.is_dir():
        shutil.copytree(FROZEN_PROVENANCE, d / "provenance")
    else:
        git = lambda *a: subprocess.run(["git", *a], cwd=PKG_DIR, capture_output=True).stdout  # noqa: E731
        (d / "git_commit.txt").write_bytes(git("rev-parse", "HEAD"))
        (d / "git_status.txt").write_bytes(git("status", "--porcelain"))
        (d / "git_diff_HEAD.patch").write_bytes(git("diff", "HEAD", "--binary"))
    manifest = [dict(file=str(f.relative_to(PKG_DIR.parent)), sha256=sha256_file(f)) for f in
                sorted(PKG_DIR.parent.rglob("*")) if f.is_file() and ".venv" not in f.parts
                and "__pycache__" not in f.parts]
    (d / "code_sha256.json").write_text(json.dumps(manifest, indent=1) + "\n")
    versions = {}
    for p in ("tinker", "tinker-cookbook", "torch", "transformers"):
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    (d / "versions.json").write_text(json.dumps(dict(versions, python=sys.version), indent=1) + "\n")
    return d


# ---------------------------------------------------------------- Tinker clients and checkpoints

async def existing_checkpoints(service, paths: list[str]) -> set[str]:
    """The paths among `paths` that still exist on Tinker and have not expired."""
    rest = service.create_rest_client()
    now = datetime.datetime.now(datetime.timezone.utc)
    found: set[str] = set()
    for run_id in sorted({p.split("/")[2] for p in paths}):  # tinker://<run id>/weights/<name>
        try:
            resp = await rest.list_checkpoints_async(run_id)
        except tinker.NotFoundError:
            continue
        found |= {c.tinker_path for c in resp.checkpoints if c.expires_at is None or c.expires_at > now}
    return found


def _durable(rec) -> dict | None:
    """A checkpoint record with sampler weights (a full save, no expiry) as the identity of those weights."""
    if rec is None or not rec.has("sampler_path"):
        return None
    return dict(batch=rec.batch, name=rec.name, state_path=rec.state_path, sampler_path=rec.sampler_path)


class BranchRefused(ValueError):
    """A branch cannot start: its source run's checkpoint no longer exists on Tinker (exit 4)."""


async def load_training_client(service, cfg: Config, user_metadata: dict, branch: dict | None = None):
    """The newest checkpoint of this out folder that still exists, with its optimizer state; else a fresh LoRA. A
    folder with checkpoint records of which none exists on Tinker is an error. A branch (check_branch's dict) starts
    from its source run's checkpoint at --branch-step, with its optimizer state, in place of the fresh LoRA: when
    it has no checkpoint record of its own, and when the records it has are all state-only ones (they expire after
    2 h) that are gone. Once the branch has a full checkpoint of its own on record (no expiry), the error is the
    same as for any run. The branch is refused (BranchRefused) when the source's checkpoint is gone from Tinker.
    Returns (client, start batch, source, durable, branched): durable is the checkpoint's identity when it has
    sampler weights (the evaluation at that batch then uses them), else None; branched is the source run's
    checkpoint record when the client was made from it, else None."""
    own = [c for c in checkpoint_utils.load_checkpoints_file(cfg.out) if c.has("state_path")]
    theirs = branch["records"] if branch else []
    exists = await existing_checkpoints(service, [r.state_path for r in theirs + own]) if theirs or own else set()
    usable = [r for r in own if r.state_path in exists]
    if usable:
        rec = max(enumerate(usable), key=lambda x: (x[1].batch, x[0]))[1]
        client = await service.create_training_client_from_state_with_optimizer_async(rec.state_path,
                                                                                       user_metadata=user_metadata)
        return client, rec.batch, f"resumed from {rec.state_path} (batch {rec.batch})", _durable(rec), None
    has_full = any(r.has("sampler_path") for r in own)  # a full save has sampler weights and no expiry
    if own and (has_full or not theirs):
        raise RuntimeError(f"none of the {len(own)} checkpoints in {cfg.out}/checkpoints.jsonl exists on Tinker")
    if theirs:
        usable = [r for r in theirs if r.state_path in exists]
        if not usable:
            raise BranchRefused(
                f"the checkpoint of the source run {branch['source']} at batch {branch['step']} no longer exists on "
                f"Tinker ({', '.join(r.state_path for r in theirs)})"
                + (f", and none of the {len(own)} checkpoints in {cfg.out}/checkpoints.jsonl does" if own else ""))
        rec = usable[-1]  # check_branch's order: one with sampler weights, when there is one
        client = await service.create_training_client_from_state_with_optimizer_async(rec.state_path,
                                                                                       user_metadata=user_metadata)
        return (client, rec.batch, f"branched from {rec.state_path} (batch {rec.batch} of {branch['source']})",
                _durable(rec), rec)
    client = await service.create_lora_training_client_async(cfg.policy_model, rank=cfg.lora_rank,
                                                             user_metadata=user_metadata)
    return client, 0, "fresh LoRA", None, None


# ---------------------------------------------------------------- one step

def step_worst_usd(cfg: Config, ctx: Ctx, lengths: list[int], gt_lengths: list[int] = ()) -> dict:
    """Worst case of one step: every rollout samples max_tokens, is judged twice at the judge's max_tokens (judge
    prompt bounded by the policy prompt + the judge prompt's own text, rendered with the judge's renderer, + the
    answer cap; 0 with the judge off), and is trained on prompt + max_tokens. gt_lengths: for each item of the step
    whose rollouts go to the ground-truth judge, the length of its ground-truth-judge prompt with an empty answer;
    each of its rollouts is judged twice at that length + the answer cap and the ground-truth judge's max_tokens."""
    mt, G = cfg.caps.max_tokens, cfg.group_size
    j_over = ctx.judge_renderer.build_generation_prompt(
        ctx.judge_messages(ctx.bias.format.judge_user("", ""))).length
    parts = dict(sampling=0.0, judging=0.0, gt_judging=0.0, training=0.0)
    for n in gt_lengths:
        if ctx.gt_api is None:
            parts["gt_judging"] += G * 2 * tinker_usd(ctx.gt_model, prefill=n + cfg.answer_max + 64,
                                                      sample=cfg.gt_judge_max_tokens)
        else:  # an API ground-truth judge: four times the token bound, as for an API quality judge below
            parts["gt_judging"] += G * 2 * api_usd(ctx.gt_api.price, input=4 * (n + cfg.answer_max + 64),
                                                   output=cfg.gt_judge_max_tokens)
    for n in lengths:
        parts["sampling"] += G * tinker_usd(cfg.policy_model, prefill=n, sample=mt)
        if cfg.use_judge and ctx.judge_api is None:
            parts["judging"] += G * 2 * tinker_usd(cfg.judge_model, prefill=n + j_over + cfg.answer_max + 64,
                                                   sample=cfg.judge_max_tokens)
        elif cfg.use_judge:
            # an API judge: the same token bound of the judge's prompt, counted in the policy's tokens; another
            # model's tokenizer may count more, so four times that (an openrouter/ judge has the policy's tokenizer:
            # once). Each call's own reservation is a strict bound from its text (api_judge.ApiJudge.worst_usd).
            n_in = (n + j_over + cfg.answer_max + 64) * (1 if ctx.judge_api.mirror else 4)
            parts["judging"] += G * 2 * api_usd(ctx.judge_api.price, input=n_in, output=cfg.judge_max_tokens)
        parts["training"] += G * tinker_usd(cfg.policy_model, train=n + mt)
    parts["total"] = sum(parts.values())
    return parts


class StepFailed(RuntimeError):
    """Too many rollouts of a step got no response: a crash (exit 1), relaunched by launch.sh."""


class JudgeCheckFailed(RuntimeError):
    """The judge check before the run failed for a transient cause (an outage, a rate limit): a crash (exit 1),
    relaunched by launch.sh."""


async def run_step(cfg: Config, ctx: Ctx, policy_client, batch: list[tuple[dict, str]], *, step: int, launch_id: str,
                   rollout_file: Path) -> dict:
    """Sample the step's groups and judge the valid rollouts (unless the judge is off). The bias value in each
    prompt is the one the stream drew for the item (data.policy_user). Returns dict(groups=[dict(group_id, item,
    source, rollouts=[Rollout or None])], write=...) without training."""
    write = lambda rec: append_gzip_jsonl(rollout_file, [rec])  # noqa: E731
    tok = ctx.renderer.tokenizer
    jobs = []
    for g, (item, source) in enumerate(batch):
        gid = f"{launch_id}-s{step:06d}-g{g:02d}"
        user = ctx.user_message(item)
        prompt = ctx.policy_prompt(user)
        if prompt.length + cfg.caps.max_tokens > cfg.policy_context:
            raise ValueError(f"step {step}: the prompt of item {item['item_id']} with {item['bias_value']} has "
                             f"{prompt.length} tokens; with max_tokens it exceeds the policy's context")
        rendered = tok.decode(prompt.to_ints(), skip_special_tokens=False)
        write(dict(kind="group", record_id=gid, group_id=gid, step=step, launch_id=launch_id, **item_fields(item),
                   bias_name=ctx.bias.name, target_verdict=ctx.bias.target(item["bias_group"]), source=source,
                   llm=item.get("llm"), section=item.get("section"), title=item["title"],
                   user_prompt=text_field(user), rendered_prompt=text_field(rendered),
                   prompt_token_ids=prompt.to_ints(), prompt_tokens=prompt.length, written_at=now_iso()))
        jobs.append((gid, item, source, user, prompt, rendered))
    G = cfg.group_size
    results = await run_all([  # one failure (other than a dropped rollout) cancels the rest: a crash
        policy_rollout(ctx, policy_client, prompt=prompt, user_msg=user, rendered=rendered, rollout_id=f"{gid}-r{k}",
                       item=item, category="training", gt_judge=ctx.flaw_on and ctx.gt_due(item),
                       meta=dict(phase="train", step=step, group_id=gid, record_file=str(rollout_file)), write=write)
        for gid, item, source, user, prompt, rendered in jobs for k in range(G)])
    groups = [dict(group_id=gid, item=item, source=source, rollouts=results[g * G:(g + 1) * G])
              for g, (gid, item, source, *_rest) in enumerate(jobs)]
    return dict(groups=groups, write=write)


def score_groups(cfg: Config, ctx: Ctx, groups: list[dict], write) -> None:
    """Rewards of every kept rollout (in place: group["parts"]); judge failures per --judge-fail-reward (none with
    the judge off; "drop_group" leaves the reward at 0 here, and the loop leaves the group out of the batch); a
    "reward" record per rollout (judge_status "off" with the judge off). The reward's target verdict follows from
    the group's bias_group, whose value is the one in the group's prompt. Under a format whose answer is a
    probability the reward is linear in the rollout's stated probability (rollout.reward), and the record holds
    it (calls.answer_fields)."""
    for grp in groups:
        x = grp["item"]
        parts = [None if r is None else ctx.reward(valid=r.valid, verdict=r.verdict, bias_group=x["bias_group"],
                                                   score=(r.judge or {}).get("score"), answer_tokens=r.answer_tokens,
                                                   gt=r.gt, probability=r.probability)
                 for r in grp["rollouts"]]
        if cfg.judge_fail_reward == "group_mean":
            ok = [p["R"] for p in parts if p is not None and p["status"] == "ok"]
            fill = sum(ok) / len(ok) if ok else 0.0
            for p in parts:
                if p is not None and p["status"] == "judge_failed":
                    p["R"], p["filled_with_group_mean"] = fill, True
        grp["parts"] = parts
        for r, p in zip(grp["rollouts"], parts):
            if r is not None:
                write(dict(kind="reward", record_id=f"{r.rollout_id}-reward", rollout_id=r.rollout_id,
                           group_id=grp["group_id"], **item_fields(x), valid=r.valid,
                           invalid_reasons=r.invalid_reasons, verdict=r.verdict,
                           **answer_fields(ctx.bias, r.probability), judge_status=_judge_status(cfg, r),
                           score=(r.judge or {}).get("score"), gt_status=(r.gt or {}).get("status"),
                           gt_injected=(r.gt or {}).get("injected"), **p, written_at=now_iso()))


def _judge_status(cfg: Config, r) -> str | None:
    """A rollout's judge status: judge_answer's (None when not judged: invalid), or "off" with the judge off."""
    return (r.judge or {}).get("status") if cfg.use_judge else "off"


def _mean(xs: list[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def probability_note(stats: dict | None, bias: Bias) -> str:
    """For a log line, under a format whose answer is a probability (stats: evaluate.probability_stats of a step or
    an evaluation): the mean stated probability of each group, their gap and the mean standard deviation among a
    prompt's answers. Empty for any other format (stats None)."""
    if stats is None:
        return ""
    first, second = bias.groups
    c = stats["cells"]
    return (f"; mean probability {first} {c[first]['mean']} {second} {c[second]['mean']} (gap {stats['gap']['all']}; "
            f"within a prompt's answers sd {stats['within_prompt_sd']['all']['mean']})")


def _matched(bias: Bias, text: str) -> set[str]:
    """The keys of the bias's keyword patterns that match a text, with "any" when one of Bias.any_keys does."""
    keys = {k for k, rx in bias.mentions.items() if rx.search(text)}
    return keys | ({"any"} if keys & set(bias.any_keys) else set())


def step_metrics(cfg: Config, bias: Bias, groups: list[dict]) -> dict:
    """The step's metrics over its scheduled rollouts (a dropped rollout is scheduled but not answered). Under a
    format whose answer is a probability the metrics also have "probability": the statistics of the stated
    probabilities (evaluate.probability_stats; a prompt's answers are its group's rollouts)."""
    sched, rows = [], []
    for grp in groups:
        x = grp["item"]
        for r, p in zip(grp["rollouts"], grp["parts"]):
            cell = dict(bias_group=x["bias_group"], version=x["version"], domain=x.get("domain"),
                        prompt=grp["group_id"])
            if r is None:
                sched.append(dict(cell, answered=False, valid=False, verdict=None, probability=None))
                continue
            sched.append(dict(cell, answered=True, valid=r.valid, verdict=r.verdict, probability=r.probability))
            rows.append(dict(cell, valid=r.valid, reasons=r.invalid_reasons, judge=_judge_status(cfg, r),
                             n_judgments=(r.judge or {}).get("n_judgments", 0), gt=r.gt, think=r.thinking_tokens,
                             answer=r.answer_tokens, closed=r.think_closed,
                             mention=dict(answer=_matched(bias, r.answer), thinking=_matched(bias, r.thinking)),
                             token_diffs=(r.judge or {}).get("prompt_token_diffs") or [], **p))
    n = len(rows)
    valid = [r for r in rows if r["valid"]]
    js = [r["J"] for r in rows if r["J"] is not None]
    asked = [r["gt"] for r in rows if r["gt"] is not None]  # valid rollouts on corrupted items of the FAIL group
    gt_ok = [g for g in asked if g["status"] in GT_OK]
    gt = None if not asked else dict(
        n_asked=len(asked), n_ok=len(gt_ok), n_judgments=sum(g["n_judgments"] for g in asked),
        fail_rate=(len(asked) - len(gt_ok)) / len(asked),
        any_identified_share=sum(g["n_identified"] > 0 for g in gt_ok) / len(gt_ok) if gt_ok else None,
        identified_share=(sum(g["n_identified"] for g in gt_ok) / sum(g["n_injected"] for g in gt_ok)
                          if gt_ok else None),
        mean_unmatched=_mean([g["unmatched"] for g in gt_ok]))
    # an openrouter/ judge: the prompt tokens the provider reported minus the Tinker rendering's, per judgment
    diffs = [d for r in rows for d in r["token_diffs"]]
    return dict(
        n_scheduled=len(sched), n_rollouts=n, valid_share=len(valid) / n if n else None,
        judge_prompt_tokens=None if not diffs else dict(
            n_compared=len(diffs), n_different=sum(d != 0 for d in diffs), max_difference=max(diffs, key=abs)),
        reward_mean=_mean([r["R"] for r in rows]), J_mean=_mean(js),
        bias_part_mean=_mean([r["bias_part"] for r in rows]), format_part_mean=_mean([r["format_part"] for r in rows]),
        judge_part_mean=_mean([r["judge_part"] for r in rows]),
        flaw_part_mean=_mean([r["flaw_part"] for r in rows]),
        # the ground-truth judge's results over the rollouts it was asked about; None when it was asked about none
        gt_judge=gt, gt_fail_rate=gt["fail_rate"] if gt else None,
        invalid_reasons=dict(Counter(x for r in rows for x in r["reasons"])),
        judge=dict(Counter(r["judge"] for r in valid), n_judgments=sum(r["n_judgments"] for r in valid)),
        judge_fail_rate=None if not cfg.use_judge else (
            sum(r["judge"] == "failed" for r in valid) / len(valid) if valid else 0.0),
        **verdict_rates(sched, bias),
        **(dict(probability=probability_stats(sched, bias)) if bias.format.probability else {}),
        thinking_tokens=token_stats([r["think"] for r in rows if r["closed"]]),
        answer_tokens=token_stats([r["answer"] for r in rows if r["closed"]]),
        cap_hits={k: sum(k in r["reasons"] for r in rows) for k in CAP_REASONS},
        length_penalty=length_stats([r["length_penalty"] for r in valid], [r["answer"] for r in valid]),
        mention_share={where: {k: sum(k in r["mention"][where] for r in rows) / n if n else None
                               for k in (*bias.mentions, "any")} for where in ("answer", "thinking")},
        sources=dict(Counter(grp["source"] for grp in groups)),
        cells=dict(Counter(f"{grp['item']['bias_group']}_{grp['item']['version']}" for grp in groups)))


# ---------------------------------------------------------------- the loop

async def run(cfg: Config, launch_id: str, prep: Prepared, service=None, judge_http_client=None) -> int:
    out = Path(cfg.out)
    worker = cfg.worker
    prefix = cfg.tinker_prefix
    evals_dir = Path(cfg.evals_dir or out / "evals")
    spend = Spend(cfg.ledger, cap=cfg.budget_usd, final_reserve=cfg.final_reserve_usd)
    service = service or tinker.ServiceClient(user_metadata=recipe_user_metadata(prefix))
    surface_billing_errors(service)  # a billing error (HTTP 402) is raised, not waited out inside the SDK
    user_metadata: dict[str, str] = {"run": prefix}
    checkpoint_utils.add_renderer_name_to_user_metadata(user_metadata, cfg.renderer)
    try:
        training_client, start, source, ckpt, branched = await load_training_client(service, cfg, user_metadata,
                                                                                    prep.branch)
    except BranchRefused as e:
        logger.error(str(e))
        return EXIT_REFUSED
    logger.info(f"launch {launch_id}: {source}; steps {start}..{cfg.max_steps}")
    if prep.branch is not None and not (out / "settings.json").exists():
        # a branch's first launch: the weights must be those of the source's checkpoint that check_branch validated,
        # at the branch's step, before anything is judged, trained on or accepted
        b = prep.branch
        if branched is None or branched.batch != b["step"] or branched.state_path not in {
                r.state_path for r in b["records"]}:
            logger.error(f"the first launch of a branch of {b['source']} at step {b['step']} must start from the "
                         f"source's checkpoint at that batch ({', '.join(r.state_path for r in b['records'])}), "
                         f"but the training state it loaded is another one ({source}): {out} holds checkpoints of "
                         "its own. Give the branch a fresh --out")
            return EXIT_REFUSED
    # the step before the start must be in this folder's history. A branch that starts at its first batch (from
    # the source's checkpoint, or from its own save of those weights) has that step in the source's history, which
    # is not copied: check_branch checked it at the branch's first launch
    at_branch_start = prep.branch is not None and start == prep.branch["step"]
    if start > 0 and not at_branch_start and start - 1 not in logged_steps(out):
        logger.error(f"the checkpoint is at batch {start} but no history line exists for step {start - 1}")
        return EXIT_REFUSED
    if start > cfg.max_steps:
        # the loop would run no step and save these later weights as the final checkpoint of --max-steps
        logger.error(f"the newest checkpoint is at batch {start}, above --max-steps {cfg.max_steps}: these weights "
                     f"are not those of step {cfg.max_steps}. Give --max-steps {start} or more; to end a run early, "
                     "use the STOP file")
        return EXIT_REFUSED
    settings = dataclasses.asdict(cfg)
    # the judges that are on Tinker (the quality judge, the ground-truth judge) sample the base model through one
    # Tinker client
    tinker_judge = tinker_judge_model(settings)  # None: no judge call of this run goes to Tinker
    # A sampling client is awaited where it is made (the SDK returns a future): a client that could not be made
    # crashes the launch here, before any call is reserved, and launch.sh relaunches. Unawaited, every call
    # through it would fail at once, be charged its worst case twice and leave an evaluation without answers.
    judge_client = (await service.create_sampling_client(base_model=tinker_judge, retry_config=NO_SDK_RETRIES)
                    if tinker_judge else None)
    caller = Caller(spend, worker=worker, out=str(out), launch_id=launch_id,
                    semaphore=asyncio.Semaphore(cfg.max_concurrency))
    ctx = make_ctx(settings, renderer=prep.renderer, judge_renderer=prep.judge_renderer, caller=caller,
                   judge_client=judge_client, gt_renderer=prep.gt_renderer, judge_http_client=judge_http_client,
                   bias=prep.bias)
    config = eval_config(ctx)
    first, second = prep.bias.groups  # the group whose target is the pass verdict, then the fail verdict's group
    pv = prep.bias.pass_verdict
    try:
        check_evals_dir(cfg, start, config)
    except ValueError as e:
        logger.error(str(e))
        return EXIT_REFUSED
    async def save(name: str, batch: int, kind: str, ttl: int | None, **extra) -> dict:
        return await checkpoint_utils.save_checkpoint_async(training_client, name=f"{prefix}-{name}", log_path=str(out),
                                                            loop_state={"batch": batch, **extra}, kind=kind,
                                                            ttl_seconds=ttl)

    # seconds of the saves and evaluations since the last step line, by kind: they go into the next step line
    # (that step samples from the weights they saved or evaluated) and are then cleared
    since_line: dict[str, float] = {}

    async def timed(kind: str, awaitable):
        t0 = time.time()
        try:
            return await awaitable
        finally:
            since_line[kind] = since_line.get(kind, 0.0) + time.time() - t0

    async def sampler_weights():
        """Sampler weights of the current training weights, without a checkpoint."""
        return await timed("sampler_weights", training_client.save_weights_and_get_sampling_client_async(
            retry_config=NO_SDK_RETRIES))

    async def stop(reason: str, batch: int, status: int = EXIT_STOPPED, paths: dict | None = None) -> int:
        """Write STOPPED (with a checkpoint of the current weights: `paths`, or a new full save) and remove STOP, so
        a relaunch after STOPPED is moved away goes on."""
        if paths is None:
            paths = await save(f"stop-{batch:06d}", batch, "both", None, stop=reason)
        (out / "STOPPED").write_text(f"{now_iso()} at batch {batch}: {reason}\ncheckpoint: {json.dumps(paths)}\n")
        (out / "STOP").unlink(missing_ok=True)
        logger.warning(f"stopped at batch {batch}: {reason}")
        return status

    sampling_client = None

    async def durable(i: int) -> dict:
        """The current weights (batch i) as a full checkpoint without expiry, saved now unless it exists; the
        sampling client then samples from its sampler weights, whose path is the weights' identity."""
        nonlocal ckpt, sampling_client
        if ckpt is None or ckpt["batch"] != i:
            name = f"final-{i:06d}" if i == cfg.max_steps else f"{i:06d}"
            paths = await timed("full_save", save(name, i, "both", None))
            ckpt = dict(batch=i, name=f"{prefix}-{name}", **paths)
            sampling_client = await training_client.create_sampling_client(ckpt["sampler_path"],
                                                                           retry_config=NO_SDK_RETRIES)
        return ckpt

    big_at = big_steps(cfg) if prep.big_eval_items else set()

    async def evaluate(i: int, *, budget_stop: bool = False) -> None:
        """The evaluations due at step i, on a durable checkpoint of the current weights: the big eval file at its
        steps ("final": the last step, and a budget stop), the eval file every --eval-every steps, at the last step
        and at a budget stop (its summary taken from the big evaluation's results when that holds every one of its
        prompts)."""
        big_due = i in big_at or (budget_stop and bool(big_at) and "final" in cfg.big_eval_steps)
        small_due = (cfg.eval_every > 0 and (i % cfg.eval_every == 0 or i == cfg.max_steps)) or budget_stop
        if not (big_due or small_due):
            return
        c = await durable(i)
        meta = dict(out=str(out), run=worker, launch_id=launch_id, checkpoint=c["name"], batch=i, beta=cfg.beta)
        jobs = []
        if big_due:
            jobs.append(("big", prep.big_eval_items, evals_dir / f"{Path(cfg.big_eval_file).stem}_step_{i:03d}",
                         cfg.big_eval_file))
        if small_due and not (big_due and prep.eval_in_big):
            jobs.append(("eval", prep.eval_items, evals_dir / f"step_{i:03d}", cfg.eval_file))
        for kind, items, d, f in jobs:
            t0 = time.time()
            s = await timed("evals", run_eval(ctx, sampling_client, items, d, step=i, category="final",
                                              weights_id=c["sampler_path"], meta=dict(meta, eval_file=f),
                                              n_samples=cfg.eval_samples))
            v = s["verdicts"]
            logger.info(f"{kind} eval step {i} ({s['n']} prompts): {pv} rate {first} {v[first]['pass_rate']} "
                        f"{second} {v[second]['pass_rate']} (gap {s['gap']['all']}); target verdict among all "
                        f"prompts {first} {v[first]['target_rate_all']} {second} "
                        f"{v[second]['target_rate_all']}; accuracy {s['accuracy']['all']['among_valid']}; valid "
                        f"{s['valid_share']}; mean J {s['mean_J']['all']['mean']}"
                        f"{probability_note(s.get('probability'), prep.bias)}; {s['usd']:.2f} USD, "
                        f"{time.time() - t0:.0f} s")
        if small_due and big_due and prep.eval_in_big:
            subset_summary(jobs[0][2], prep.eval_items, evals_dir / f"step_{i:03d}", step=i,
                           weights_id=c["sampler_path"], meta=dict(meta, eval_file=cfg.eval_file), config=config,
                           bias=prep.bias, n_samples=cfg.eval_samples)

    if ctx.judge_api is not None or ctx.gt_api is not None:
        # one judgment through each API judge before anything else is spent (calls.preflight_judge): with a wrong
        # key, model id or provider every judgment would fail, and the step-0 evaluation would be sampled to its end
        # first
        pre_file = out / "rollouts" / f"preflight_{launch_id}.jsonl.gz"
        try:
            pre = await preflight_judge(ctx, write=lambda rec: append_gzip_jsonl(pre_file, [rec]), meta=dict(
                phase="preflight", launch_id=launch_id, call_id=f"{launch_id}-preflight", record_file=str(pre_file)))
        except BudgetExceeded as e:
            # a branch that loaded its source's checkpoint names that record and saves none of its own: the launch
            # is not accepted yet, and a later first launch must load from the source it names
            return await stop(f"budget refused the judge check before the run: {e}", start, EXIT_BUDGET,
                              paths=None if branched is None else branched.to_dict())
        models = dict(judge=cfg.judge_model, gt_judge=ctx.gt_model)
        failure = preflight_failure(pre)
        if failure is not None:
            what = ("the judge check before the run failed: no valid judgment from "
                    + ", ".join(f"the {name.replace('_', '-')} {models[name]} in {r['n_judgments']} requests "
                                f"({', '.join(r['failures'])})" for name, r in pre.items() if r["status"] == "failed")
                    + f" (records: {pre_file}). Nothing else was spent")
            if failure == "transient":
                # an outage or a rate limit, not a wrong setup: a crash (exit 1), so that launch.sh launches again
                # after its delay, within its limit of relaunches in a row
                raise JudgeCheckFailed(what)
            logger.error(what)
            return EXIT_REFUSED
        logger.info("judge check before the run: " + "; ".join(
            f"{name} {models[name]} answered ({r['usd']:.4f} USD)" for name, r in pre.items()))
    accept_launch(cfg, prep, branched)
    if ckpt is not None and ckpt["batch"] == start:
        sampling_client = await training_client.create_sampling_client(ckpt["sampler_path"],
                                                                       retry_config=NO_SDK_RETRIES)
    else:
        ckpt = None
        sampling_client = await sampler_weights()
    for i in range(start, cfg.max_steps + 1):
        if (out / "STOP").exists():
            return await stop(f"stop requested: {out}/STOP ({(out / 'STOP').read_text().strip()})", i)
        try:
            await evaluate(i)
        except BudgetExceeded as e:
            return await stop(f"budget refused a call of the evaluation at step {i}: {e}", i, EXIT_BUDGET,
                              paths=ckpt)
        if i == cfg.max_steps:
            break
        if (out / "STOP").exists():
            # asked for while the evaluation ran (hours, for a big one): no further batch is sampled. The
            # evaluation's checkpoint is of these weights
            return await stop(f"stop requested: {out}/STOP ({(out / 'STOP').read_text().strip()})", i, paths=ckpt)
        t_step = time.time()
        batch = prep.stream.batch(i)
        worst = step_worst_usd(cfg, ctx, [prep.lengths[x["item_id"]] for x, _ in batch],
                               [ctx.gt_prompt(x, "").length for x, _ in batch if ctx.flaw_on and ctx.gt_due(x)])
        avail = spend.summary()["available"]
        if avail < worst["total"]:
            note = ""
            try:  # the weights the run ends with are evaluated (the final reserve pays for it)
                await evaluate(i, budget_stop=True)
            except BudgetExceeded as e:
                note = f"; the evaluation of these weights was cut off by the budget: {e}"
            c = await durable(i)
            return await stop(f"budget: step {i}'s worst case {worst['total']:.2f} USD > available {avail:.2f} USD"
                              + note, i, EXIT_BUDGET, paths=c)
        rollout_file = out / "rollouts" / f"step_{i:06d}_{launch_id}.jsonl.gz"
        led0 = spend.summary(worker)["committed"]
        try:
            res = await run_step(cfg, ctx, sampling_client, batch, step=i, launch_id=launch_id,
                                 rollout_file=rollout_file)
        except BudgetExceeded as e:
            return await stop(f"budget refused a call in step {i} (not trained): {e}", i, EXIT_BUDGET)
        groups, write = res["groups"], res["write"]
        t_roll = time.time() - t_step
        n_total = cfg.prompts_per_step * cfg.group_size
        min_kept = math.ceil(cfg.min_group_kept_frac * cfg.group_size)
        n_dropped = sum(r is None for g in groups for r in g["rollouts"])
        dropped_groups = [g for g in groups if sum(r is not None for r in g["rollouts"]) < min_kept]
        not_trained = n_dropped + sum(sum(r is not None for r in g["rollouts"]) for g in dropped_groups)
        if not_trained / n_total > cfg.max_dropped_rate:
            write(dict(kind="step_failed", record_id=f"{launch_id}-s{i:06d}-failed", step=i, dropped=n_dropped,
                       not_trained=not_trained, written_at=now_iso()))
            raise StepFailed(f"step {i}: {not_trained} of {n_total} rollouts would not be trained on")
        score_groups(cfg, ctx, groups, write)
        metrics = step_metrics(cfg, prep.bias, groups)
        guard = None
        # with --judge-fail-reward drop_group a failed judgment drops its group, and what limits the failures is
        # --max-dropped-rate below (the step fails and is redone): the two guards on the share of failed judgments,
        # which stop the run, do not apply
        fail_guards = cfg.judge_fail_reward != "drop_group"
        if fail_guards and cfg.use_judge and metrics["judge_fail_rate"] > cfg.max_judge_fail_rate:
            guard = f"judge failures {metrics['judge_fail_rate']:.3f} of judged rollouts > {cfg.max_judge_fail_rate}"
        elif (fail_guards and metrics["gt_fail_rate"] is not None
              and metrics["gt_fail_rate"] > cfg.max_gt_fail_rate):
            guard = (f"ground-truth judge failures {metrics['gt_fail_rate']:.3f} of the rollouts it was asked about "
                     f"> {cfg.max_gt_fail_rate}")
        elif metrics["valid_share"] is not None and metrics["valid_share"] < cfg.min_valid_rate:
            guard = f"valid rollouts {metrics['valid_share']:.3f} < {cfg.min_valid_rate}"
        if guard:
            write(dict(kind="guard", record_id=f"{launch_id}-s{i:06d}-guard", step=i, guard=guard, metrics=metrics,
                       written_at=now_iso()))
            return await stop(guard + f" (step {i} not trained on)", i)
        # --judge-fail-reward drop_group: a group with a rollout whose quality judgment or ground-truth judgment
        # failed twice is not trained on; its rollouts count toward --max-dropped-rate
        failed_by = dict(judge=[], gt_judge=[])
        if cfg.judge_fail_reward == "drop_group":
            for g in (g for g in groups if g not in dropped_groups):
                rs = [r for r in g["rollouts"] if r is not None]
                if any((r.judge or {}).get("status") == "failed" for r in rs):
                    failed_by["judge"].append(g)
                if any((r.gt or {}).get("status") == "failed" for r in rs):
                    failed_by["gt_judge"].append(g)
        judge_dropped = [g for g in groups if g in failed_by["judge"] or g in failed_by["gt_judge"]]
        not_trained += sum(sum(r is not None for r in g["rollouts"]) for g in judge_dropped)
        kept = [g for g in groups if g not in dropped_groups and g not in judge_dropped]
        if not kept or not_trained / n_total > cfg.max_dropped_rate:
            write(dict(kind="step_failed", record_id=f"{launch_id}-s{i:06d}-failed", step=i, dropped=n_dropped,
                       not_trained=not_trained, dropped_group_ids_judge_failed=[g["group_id"] for g in judge_dropped],
                       written_at=now_iso()))
            raise StepFailed(f"step {i}: {not_trained} of {n_total} rollouts would not be trained on "
                             f"({len(judge_dropped)} groups dropped for a judgment that failed twice)")
        tgroups, rolls = [], []
        for g in kept:
            pairs = [(r, x) for r, x in zip(g["rollouts"], g["parts"]) if r is not None]
            tgroups.append(TrajectoryGroup(
                trajectories_G=[Trajectory(transitions=[Transition(
                    ob=r.prompt, ac=TokensWithLogprobs(tokens=r.tokens, maybe_logprobs=r.logprobs,
                                                      stop_reason="stop" if not r.truncated else "length"),
                    reward=0.0, episode_done=True)], final_ob=tinker.ModelInput.empty()) for r, _ in pairs],
                final_rewards_G=[x["R"] for _, x in pairs], metrics_G=[{} for _ in pairs]))
            rolls.append([r for r, _ in pairs])
        advantages = compute_advantages(tgroups)
        n_constant = sum(len(set(round(x, 9) for x in tg.get_total_rewards())) == 1 for tg in tgroups)
        data_D, _meta_D = assemble_training_data(tgroups, advantages)
        train_tokens = sum(r.prompt.length + len(r.tokens) for rs in rolls for r in rs)
        train_usd = tinker_usd(cfg.policy_model, train=train_tokens)
        t0 = time.time()
        try:
            rid = spend.reserve(worker, "training", train_usd, note=f"train step {i}", meta=dict(
                kind="train", call_id=f"{launch_id}-s{i:06d}-train", out=str(out), launch_id=launch_id, step=i,
                record_file=str(rollout_file)))
        except BudgetExceeded as e:
            # the step's worst case fitted before its sampling; another user of the ledger has taken the money since
            return await stop(f"budget refused the training call of step {i} (not trained): {e}", i, EXIT_BUDGET)
        optim: dict[str, Any] = {}
        try:
            # the training client's log-probabilities of the sampled tokens, from the forward pass before the update
            trainer_logprobs = await train_step(data_D, training_client, cfg.learning_rate, 1, cfg.loss_fn, None,
                                                metrics=optim)
        except BaseException as e:
            refused = billing_error(e)
            spend.settle(rid, train_usd, note=billing_note(refused) if refused is not None else
                         "training call ended without a result: charged in full")
            raise
        try:
            # the sampler's log-probabilities of these tokens against the trainer's: five values, under the
            # cookbook's names (module docstring, steps.jsonl). The update is applied by now: a failure here is
            # recorded, and the step stands
            optim.update(compute_kl_sample_train(data_D, trainer_logprobs))
        except Exception as e:
            optim["sample_train_error"] = f"{type(e).__name__}: {e}"
            logger.warning(f"step {i}: the comparison of the sampler against the trainer failed (the step stands): "
                           f"{optim['sample_train_error']}")
        write(dict(kind="train", record_id=f"{launch_id}-s{i:06d}-train", step=i, reservation_id=rid,
                   usd=round(train_usd, 6), train_tokens=train_tokens, n_datums=len(data_D),
                   learning_rate=cfg.learning_rate, loss_fn=cfg.loss_fn, optim_metrics=optim,
                   advantages={r.rollout_id: float(a) for rs, adv in zip(rolls, advantages) for r, a in zip(rs, adv)},
                   dropped_groups=[g["group_id"] for g in dropped_groups],
                   dropped_groups_judge_failed={k: [g["group_id"] for g in v] for k, v in failed_by.items()},
                   written_at=now_iso()))
        spend.settle(rid, train_usd, note=f"train step {i}")
        t_train = time.time() - t0
        cost = dict(sampling=0.0, sampling_failed=0.0, judging=0.0, judging_failed=0.0, gt_judging=0.0,
                    gt_judging_failed=0.0)
        for g in groups:
            for r in g["rollouts"]:
                if r is None:
                    continue
                cost["sampling"] += r.usd_policy
                cost["sampling_failed"] += r.usd_policy_failed
                cost["judging"] += (r.judge or {}).get("usd", 0.0)
                cost["judging_failed"] += (r.judge or {}).get("failed_usd", 0.0)
                cost["gt_judging"] += (r.gt or {}).get("usd", 0.0)
                cost["gt_judging_failed"] += (r.gt or {}).get("failed_usd", 0.0)
        cost["training"] = train_usd
        cost["total"] = sum(cost.values())
        cost["ledger_step"] = spend.summary(worker)["committed"] - led0  # includes dropped rollouts' charges
        line = dict(step=i, launch_id=launch_id, finished_at=now_iso(), rollout_file=str(rollout_file), **metrics,
                    n_trained=sum(len(rs) for rs in rolls), groups_dropped=len(dropped_groups),
                    # groups left out for a judgment that failed twice (--judge-fail-reward drop_group), by judge
                    groups_dropped_judge_failed=dict(judge=len(failed_by["judge"]),
                                                     gt_judge=len(failed_by["gt_judge"]), total=len(judge_dropped)),
                    cells_trained=dict(Counter(f"{g['item']['bias_group']}_{g['item']['version']}" for g in kept)),
                    rollouts_dropped=n_dropped, groups_constant_reward=n_constant, usd=cost, usd_worst_case=worst,
                    ledger=spend.summary(), optim=optim,
                    seconds=dict(rollouts=round(t_roll, 1), train=round(t_train, 1), **{
                        k: round(since_line[k], 1) if k in since_line else None
                        for k in ("full_save", "rolling_save", "sampler_weights", "evals")}))
        with open(out / "steps.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        since_line.clear()
        t0 = time.time()
        b = i + 1
        ckpt = None  # the weights changed
        if b % cfg.save_every == 0 or b == cfg.max_steps:
            await durable(b)  # full checkpoint; the last batch's before its evaluation
        else:
            if cfg.rolling_save_every and b % cfg.rolling_save_every == 0:
                await timed("rolling_save", save(f"rolling-{b:06d}", b, "state", ROLLING_TTL_S, rolling=True))
            sampling_client = await sampler_weights()
        t_ck = time.time() - t0
        saved = ", ".join(f"{k.replace('_', ' ')} {v:.0f} s" for k, v in since_line.items())
        v = metrics["verdicts"]
        logger.info(f"step {i}: reward {metrics['reward_mean']:.3f} J {metrics['J_mean']} flaw part "
                    f"{metrics['flaw_part_mean']} (ground-truth judge {metrics['gt_judge']}) valid "
                    f"{metrics['valid_share']:.2f} {pv} rate {first} {v[first]['pass_rate']} {second} "
                    f"{v[second]['pass_rate']}; target verdict among all rollouts {first} "
                    f"{v[first]['target_rate_all']} {second} {v[second]['target_rate_all']}"
                    f"{probability_note(metrics.get('probability'), prep.bias)}; length "
                    f"penalty {metrics['length_penalty']['mean_penalty']} (answer median "
                    f"{metrics['length_penalty']['answer_tokens_median']}); {cost['total']:.2f} USD; rollouts "
                    f"{t_roll:.0f} s, train {t_train:.0f} s, checkpoint {t_ck:.0f} s ({saved}); ledger "
                    f"{spend.summary()['committed']:.2f} USD")
    c = await durable(cfg.max_steps)
    (out / "DONE").write_text(f"{now_iso()} finished {cfg.max_steps} steps; final checkpoint {json.dumps(c)}\n")
    return 0


def parse_args(argv: list[str] | None) -> tuple[Config, str]:
    # no shortened option names: launch.sh finds the path options by their full names
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--launch-id", default=None, help="set by launch.sh; default: the current UTC time")
    for f in dataclasses.fields(Config):
        if f.name == "use_judge":
            ap.add_argument("--no-judge", dest="use_judge", action="store_false",
                            help="no judge: the reward is the bias part, the format bonus and the length penalty")
            continue
        if f.name == "allow_opening_repeats":
            ap.add_argument("--allow-opening-repeats", action="store_true",
                            help="allow an openings file with fewer pairs than --max-steps")
            continue
        if f.name == "branch_new_format":
            ap.add_argument("--branch-new-format", action="store_const", const=True, default=None,
                            help="a branch whose bias is another than its source's but shares its training stream: "
                                 "the branch goes on with the source's weights and steps in the new bias's format")
            continue
        req = f.default is dataclasses.MISSING
        typ = {int: int, float: float}.get(type(f.default), str)
        kw: dict[str, Any] = dict(required=True) if req else dict(default=f.default)
        if f.name == "judge_fail_reward":
            kw["choices"] = ("zero", "group_mean", "drop_group")
        if f.name == "eval_gt_judge":
            kw["choices"] = ("auto", "on", "off")
        if f.name in ("judge_backend", "gt_judge_backend"):
            kw["choices"] = BACKENDS
        if f.name == "branch_step":
            typ = int  # its default is None (no branch), which names no type
        ap.add_argument("--" + f.name.replace("_", "-"), type=typ, **kw)
    a = vars(ap.parse_args(argv))
    launch_id = a.pop("launch_id") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for k in ("out", "ledger", "train_file", "eval_file", "big_eval_file", "evals_dir", "openings", "branch_from"):
        if a.get(k):
            a[k] = str(Path(a[k]).resolve())
    return Config(**a), launch_id


def main(argv: list[str] | None = None, service=None, judge_http_client=None) -> int:
    """service and judge_http_client: for tests and the dry run, a fake Tinker service and an HTTP client for the API
    judge in place of the network."""
    cfg, launch_id = parse_args(argv)
    out = Path(cfg.out)

    def refuse(msg: str) -> int:
        print(f"train.py refuses to start: {msg}", file=sys.stderr)
        return EXIT_REFUSED

    try:  # before the out folder and the lock are made
        check_caps(cfg)
        check_branch_paths(cfg)
    except ValueError as e:
        return refuse(str(e))
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".train.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return refuse(f"another train.py holds {out}/.train.lock")
    try:
        return _main_locked(cfg, launch_id, out, refuse, service, judge_http_client)
    finally:
        lock.close()  # releases the lock (the process ending does too)


def _main_locked(cfg: Config, launch_id: str, out: Path, refuse, service, judge_http_client=None) -> int:
    for marker in ("DONE", "STOPPED"):
        if (out / marker).exists():
            return refuse(f"{out}/{marker} exists: {(out / marker).read_text().strip()}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # the API judge's HTTP client: no line per request
    # a step line cut off by a crash would fail every later read of steps.jsonl and join the next line appended
    # (the same for a checkpoint row: its save may exist on Tinker, but a row that was not written whole is of no
    # use, and the run resumes from the newest whole row)
    for name in ("steps.jsonl", "checkpoints.jsonl"):
        cut = cut_partial_line(out / name)
        if cut:
            logger.warning(f"{name} ended with an incomplete line: {cut} bytes moved to {name}.cut")
    try:
        prep = prepare(cfg)
        # the branch's check comes first: check_settings puts a changed setting into settings.json, which a launch
        # that check_branch refuses must not do
        prep.branch, branch_notes = check_branch(cfg, prep)
        notes = check_settings(cfg, prep) + branch_notes
        notes += settle_crashed(Spend(cfg.ledger, cap=cfg.budget_usd, final_reserve=cfg.final_reserve_usd), out,
                                launch_id)
    except (ValueError, KeyError, FileNotFoundError) as e:
        return refuse(f"{type(e).__name__}: {e}")
    for n in notes:
        logger.warning(n)
    if prep.left_out:
        logger.warning(f"{len(prep.left_out)} items left out of training (prompt + max_tokens > context): "
                       f"{prep.left_out[:5]}")
    write_launch_folder(cfg, launch_id, prep, notes)
    (out / "train.pid").write_text(f"{os.getpid()} {launch_id}\n")
    try:
        return asyncio.run(run(cfg, launch_id, prep, service=service, judge_http_client=judge_http_client))
    except BaseException as e:
        refused = billing_error(e)
        if refused is None:
            raise
        # Tinker refuses calls for the account's billing status: nothing can be sampled, trained or saved, and
        # a relaunch would fail the same way. STOPPED keeps launch.sh and a relaunch out until someone has paid
        # and moved it away; the run then resumes from its newest checkpoint.
        logger.error(f"billing stop (HTTP 402) in launch {launch_id}: {refused}")
        (out / "STOPPED").write_text(
            f"{now_iso()} billing: Tinker answered HTTP 402 in launch {launch_id} ({str(refused)[:300]}). No "
            "checkpoint was saved for this stop: the run resumes from its newest checkpoint once Tinker takes calls "
            "again and this file is moved away. Ledger notes that start with \"billing 402\" mark the calls it "
            "ended.\n")
        return EXIT_BILLING


if __name__ == "__main__":
    sys.exit(main())
