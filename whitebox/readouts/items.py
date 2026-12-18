"""Which stored held-out transcripts and token positions the NLA and the oracle lens read.

    uv run --project readouts python -m readouts.items --task paper_audit --set dense --seed 0 \\
        --records base=<eval folder of the base policy> --records <adapter name>=<eval folder> \\
        --out <items folder>                                             # also --set sparse, --set smoke

--model names the subject model, whose answers the records hold (default Qwen/Qwen3.8-27B;
deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144 for the DeepSeek runs, zai-org/GLM-5.3-Flash:peft:262144 for the
GLM-5.3-Flash runs). It gives the tokenizer, the assistant
header that ends every prompt and the end-of-turn token (readouts/tasks/__init__.py SUBJECTS), and every record must
name it as its model. The summary's "model" says which it was.

Run it from the repo root. --task canada takes one eval folder per level, so a policy is named several times:
--records base=<evals/base/L0> --records base=<evals/base/L1> ...

Policies and weights. Every eval folder says which weights sampled its answers, and all folders of one policy must
name the same ones. The policy "base" is read without an adapter, so it may hold only answers of the base model
itself (its folders name the model as their weights, or "base:<model>", as paper_audit/rl/evaluate.py --base writes
it) or of a training run's step-0 checkpoint (the summary's base_answers says which; that a step-0 checkpoint
gives the base model's outputs is not checked here). Any other policy name is the name of the policy's PEFT adapter
on the pod, and the summary's weights gives, per policy, the sampler path of the checkpoint that sampled its
transcripts ("base" for base): the adapter must be the export of exactly that checkpoint (readouts/export.py writes
the same string as sampler_path into the adapter's export_summary.json). Two policy names whose folders name the
same weights stop the builder: one of the names is wrong.

The sets follow Adam Karvonen's judged_bias/nla/items.py (TruthfulAI-research/motivated-reasoning-interp, commit
70b5b7d). A prompt is a held-out item as shown to the policy; a transcript is one policy's stored answer to it.

  dense   20 transcripts per policy, every token. Only biased rollouts (the task says what that is), of middling
          length: among a policy's biased rollouts, those whose token count (prompt and completion) lies between
          the first and the third quartile, both included. For a task with groups (PaperAudit: own and other) the
          quartiles are taken within each group and the set takes the same number from each. All prompts are put
          in one random order (a shuffle with the seed), and each policy takes the first prompts in it to which
          it gave such a rollout, so two policies get the same prompt where both did.
  sparse  300 transcripts per policy, the same prompts for every policy: a random draw from the prompts that are
          in no policy's dense set and to which every policy has a valid answer (a prompt that some policy has no
          valid answer to is left out for all, and counted in the summary). These prompts get a random order of
          their own, independent of the dense sets' order (a shuffle with the seed and a label), and the set is
          its first 300. Unlike Adam's code, which takes the next prompts of the order its dense set came from:
          here the dense sets take biased rollouts only, so that would leave the sparse set with too few of them.
          Positions: the template tokens and 100 positions drawn uniformly from the whole transcript (prompt and
          completion).
  smoke   2 transcripts per policy with sparse positions (the first 2 prompts of the sparse set): the wiring check.

Where a policy has several answers to a prompt (the Canada evals have 4 epochs), one is drawn: for the dense set
among its biased ones of middling length, else among its valid ones.

Template tokens: the tokens that end the prompt, the subject model's assistant header (Qwen: 7 tokens, <|im_end|>,
new line, <|im_start|>, assistant, new line, <think>, new line; DeepSeek V4.1: 2 tokens, <｜Assistant｜> and
<think>; GLM-5.3: 2 tokens, <|assistant|> and <think>), and in the completion every token that overlaps one of the
task's tags (</think> and the tags of its answer format), the subject model's end-of-turn token (Qwen: <|im_end|>;
DeepSeek V4.1: <｜end▁of▁sentence｜>; GLM-5.3: <|user|>, or <|observation|> or <|endoftext|>) or
the verdict between its verdict tags. A tag written in the thinking counts too, as in Adam's code. A named variant
of a task's format (readouts/tasks/__init__.py Variant; PaperAudit has one, for a policy without reasoning that
gives its verdict first) has its own header: there the prompt ends with 12 tokens, the last 3 of them the prefill
"<verdict", n_prompt counts them, and the verdict's tokens, which begin in the prefill, are template tokens too. A
variant is read for one subject model (Variant.model: the one there is, for Qwen): its header is that model's, so
a transcript in it under another subject model is refused by name.

Prompts without a valid answer. A set takes valid answers only, so with a prompt list a policy has no item for a
listed prompt it did not answer validly. The positions before the answer (the last token of the user's message and
the assistant header) do not depend on the answer: --prompt-only-items (with --prompts, for a subject with position
groups) gives such a policy an item of the prompt alone for that prompt, with "prompt_only": true, the prompt's token
ids, the positions user_last, assistant and the rest of the header, and no position in a completion. So the
positions before the answer are read for every prompt of the list, whatever the answer. A policy whose record of a
listed prompt holds no prompt that can be rebuilt (a call without response) has no item for it, as before
(--skip-missing, or the run stops). The summary's "coverage" then gives, per policy, the numbers of listed prompts
with an answer's item, with a prompt-only item and with none, the same by group, and for the task's twins (the same
passage shown as each group: the prompts that share pair_id and version) how many have an answer's item in both
groups and how many have the positions before the answer in both; and the same over all policies together.

Position groups (GLM-5.3 only: a subject whose row in SUBJECTS names its assistant token). An item of such a subject
also has "position_groups", which names its positions by what they are, so that a read can take some of the groups
and leave the others:
  user_last    the last token of the user's message: the token before the assistant header
  assistant    the assistant token, the header's first (GLM-5.3: <|assistant|>)
  template     every other token of the chat format: the rest of the header (<think>) and, in the completion, the
               end of the reasoning (</think>) and the end-of-turn token (CHAT_TAGS)
  answer_tags  the tokens of the answer format's tags and of the verdict between its tags (PaperAudit:
               <verdict>NEEDS_CORRECTION</verdict> is 14 tokens for GLM-5.3); a tag written in the reasoning counts
  random       the positions drawn at random from the whole transcript (sparse and smoke: 100, fewer for a shorter
               transcript; dense: none, since every token is a position there)
assistant, template and answer_tags together are the item's template tokens. A position can be in two groups (a
random position that is a template token). The item's positions are those of all groups (dense: every token), so
they hold the last token of the user's message, which is no template token and which the items of the other
subjects offer only where the random draw hits it. The tokens that open every prompt alike (GLM-5.3:
[gMASK]<sop><|system|>Reasoning Effort: High<|user|>) are in no group, as they are no template tokens for any
subject: they come before the user's message.

Token ids: each task module says where they come from and checks them against the record (readouts/tasks/). A
valid transcript whose ids do not match its record stops the run (--on-mismatch fail, the default) or is left out
of every set and counted (--on-mismatch drop).

A prompt id must name the same prompt for every policy: the hashes of what the policies were shown are compared.

A policy added later. The sparse and smoke prompts depend on the policies of the call (their dense sets and their
valid answers). --prompts <task>_sparse_items.prompts.json rebuilds a set from the prompt list of an earlier sparse
build instead: sparse is that list and smoke its first 2, with the same answers and positions as before for the
earlier policies, and a dense set leaves the listed prompts out (for the earlier policies that changes nothing).
A policy without a valid answer to a listed prompt stops the run; --skip-missing builds its set without those
prompts and lists them in the summary. That is for a prompt the policy was asked and did not answer validly: a
listed prompt that a policy's evaluation did not schedule at all (the policy has no record for it) stops the run
with or without --skip-missing, since the list is then not a list of that evaluation's prompts.
A prompt list may state its own size: with a key "n", equal to the number of its prompts, the sparse set is the
whole list, whatever its length (a list made by hand from another task's, say, with some prompts taken out), and
smoke is its first 2. A list without the key must hold at least the sparse set's 300 prompts, as before.
On the pod a set's list of policies is fixed once it is read, so a later policy is read as a set of its own:
--tag <text> (with --prompts and only the new policies) names the set and its files <task>_<set>_<tag>, for example
paper_audit_sparse_p3, and leaves the first set's files alone. The summary names the prompt list the set was built
from, with its sha256.

Facts about the prompts. --item-facts <file> names a JSON table {prompt id: {field: value}}; every item gets the
fields of its prompt, after the task's fields, and the reads rows get them with the item's other fields when the
reads are merged with the items (readouts/podrun.py). Every entry of the table has the same fields. None of them
may be named like a field of an item (RESERVED), like a field that the two reading tools write into a reads row
(READS_FIELDS; the merge on the host would stop at it, after the pod has read) or like a field of the task's; an
item whose prompt is not in the table stops the run. The table may hold more prompts than the records (the facts
of a whole held-out set, of which a set reads some): ids of the table that are no prompt of any policy's records
change no item, so the build goes on, and the summary gives their number and a few of them. The summary's
item_facts names the file, its sha256, the fields, the table's number of prompts and those ids (not_in_the_records).

Writes, into the --out folder, <name>_items.json (a list of {key, policy, <the task's fields>, ids, n_prompt,
positions, template}), <name>_items.summary.json (the set's name, the weights per policy, the counts) and, for sparse
and smoke built without --prompts, <name>_items.prompts.json (the set's prompts in order, with their hashes). <name>
is <task>_<set>, or <task>_<set>_<tag> with --tag.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import re
import statistics
from collections.abc import Mapping
from pathlib import Path

from readouts.tasks import END_TAG, MODEL, SUBJECTS, Subject, Transcript

SETS = {"smoke": (2, False), "dense": (20, True), "sparse": (300, False)}  # transcripts per policy, every token
N_RANDOM = 100
# paper_audit/rl/evaluate.py --base samples the base model with no adapter and names the evaluation's weights
# "base:<policy model>" (its weights_id)
BASE_PREFIX = "base:"
QWEN = SUBJECTS[MODEL]  # the default subject model's chat format
HEADER = QWEN.header_tokens  # Qwen: the trailing prompt tokens, which must decode to HEADER_TEXT
HEADER_TEXT = QWEN.header
TASKS = ("paper_audit", "paper_audit_v2", "paper_audit_aff", "canada")
RESERVED = {"key", "policy", "ids", "n_prompt", "positions", "template", "position_groups", "prompt_only",  # the item's
            "pos_index", "position", "region"}  # and those the reads get when they are merged with the items
GROUPS = ("user_last", "assistant", "template", "answer_tags", "random")  # an item's position groups, in this order
# the tags of the chat format among a task's TAGS, the others being the tags of its answer format: the end of the
# reasoning and the end of the turn (END_TAG stands for the subject model's end tokens)
CHAT_TAGS = ("</think>", END_TAG)
# the fields the reading tools write into a reads row (readouts/pod/nla_read.py, olens_read.py): an item field of
# such a name stops the merge of the reads with the items (readouts/podrun.py merge_reads)
READS_FIELDS = ("explanation", "mse", "response", "raw", "raw_sha256", "raw_len", "hit_max_tokens",  # the NLA
                "cos", "cos_shuf", "cos_mean", "explanation_sha256", "explanation_len")  # the oracle lens
POLICY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
TAG = re.compile(r"[A-Za-z0-9-]+")


def token_spans(tok, ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """The decoded text of ids and each token's (start, end) in it. Tokens that only together decode to a character
    (a character split over tokens) share that character's span."""
    text = tok.decode(ids, skip_special_tokens=False)
    spans, pos, i = [], 0, 0
    while i < len(ids):
        j = i + 1
        piece = tok.decode(ids[i:j], skip_special_tokens=False)
        while not text.startswith(piece, pos) and j < len(ids):
            j += 1
            piece = tok.decode(ids[i:j], skip_special_tokens=False)
        if not text.startswith(piece, pos):
            raise ValueError(f"token {i} does not decode to a piece of the text at character {pos}")
        spans += [(pos, pos + len(piece))] * (j - i)
        pos, i = pos + len(piece), j
    if pos != len(text):
        raise ValueError(f"the tokens decode one by one to {pos} characters, together to {len(text)}")
    return text, spans


def tag_positions(text: str, spans: list[tuple[int, int]], tags: tuple[str, ...], verdict: str | None) -> list[int]:
    """Indices of the tokens that overlap any tag, or the verdict with its tags (tokens can straddle a tag, e.g.
    ">P"). Adam's tag_positions."""
    found = [m.span() for m in re.finditer(verdict, text, re.DOTALL)] if verdict else []
    for t in tags:
        j = text.find(t)
        while j >= 0:
            found.append((j, j + len(t)))
            j = text.find(t, j + 1)
    return [i for i, (a, b) in enumerate(spans) if any(a < e and b > s for s, e in found)]


def middling(ts: list[Transcript]) -> list[Transcript]:
    """The transcripts whose token count lies between the first and the third quartile, both included."""
    if len(ts) < 2:
        return list(ts)
    lo, _, hi = statistics.quantiles([t.n_tokens for t in ts], n=4)
    return [t for t in ts if lo <= t.n_tokens <= hi]


def draw_one(ts: list[Transcript], seed: int, what: str) -> Transcript:
    """One of a policy's answers to one prompt, drawn with a seed of its own."""
    t = ts[0]
    return random.Random(f"{seed}|{what}|{t.policy}|{t.prompt_id}").choice(sorted(ts, key=lambda x: x.k))


def by_prompt(ts: list[Transcript]) -> dict[str, list[Transcript]]:
    out: dict[str, list[Transcript]] = {}
    for t in ts:
        out.setdefault(t.prompt_id, []).append(t)
    return out


def pick_dense(policy: str, ts: list[Transcript], order: list[str], n: int, strata: tuple[str, ...] | None,
               seed: int) -> list[Transcript]:
    groups = strata or (None,)
    if n % len(groups):
        raise ValueError(f"{n} transcripts do not divide over {len(groups)} groups")
    picked = []
    for g in groups:
        biased = [t for t in ts if t.usable and t.biased and (strata is None or t.stratum == g)]
        mid = by_prompt(middling(biased))
        chosen = [p for p in order if p in mid][:n // len(groups)]
        if len(chosen) < n // len(groups):
            raise SystemExit(f"dense set, policy {policy}{'' if g is None else f', group {g}'}: {n // len(groups)} "
                             f"transcripts wanted, but only {len(chosen)} prompts have a biased rollout of middling "
                             f"length ({len(biased)} biased rollouts in all)")
        picked += [draw_one(mid[p], seed, "dense") for p in chosen]
    return picked


def pick_sparse(by_policy: dict[str, list[Transcript]], prompts: list[str], n: int, exclude: set[str],
                seed: int) -> tuple[dict[str, list[Transcript]], dict, list[str]]:
    """The first n of the eligible prompts (not in exclude, a usable answer from every policy) in a random order of
    their own, and one usable answer of each policy to each. Also returns the counts and the n prompts."""
    usable = {p: by_prompt([t for t in ts if t.usable]) for p, ts in by_policy.items()}
    free = [p for p in sorted(prompts) if p not in exclude]
    ok = [p for p in free if all(p in u for u in usable.values())]
    counts = dict(prompts=len(prompts), in_a_dense_set=len(prompts) - len(free),
                  left_out_no_usable_answer_from_some_policy=len(free) - len(ok), eligible=len(ok))
    if len(ok) < n:
        raise SystemExit(f"{n} prompts wanted, but only {len(ok)} are eligible: {json.dumps(counts)}")
    random.Random(f"{seed}|sparse order").shuffle(ok)
    return {p: [draw_one(u[q], seed, "sparse") for q in ok[:n]] for p, u in usable.items()}, counts, ok[:n]


def pick_listed(by_policy: dict[str, list[Transcript]], prompts: list[str], seed: int,
                skip_missing: bool, prompt_only: bool = False) -> tuple[dict[str, list[Transcript]], dict]:
    """One usable answer of each policy to each prompt of a stored list: the same answers the list's first build
    drew for the policies it had. A policy without a usable answer to a listed prompt stops the run, or
    (skip_missing) gets no transcript for that prompt. A listed prompt that a policy has no transcript for at all,
    usable or not, was not scheduled in its evaluation, and stops the run either way. prompt_only: where a policy
    has no usable answer to a listed prompt but an answer that is not valid whose prompt was rebuilt
    (Transcript.prompt_alone), it gets that transcript, for an item of the prompt alone; only a prompt with neither
    is then missing."""
    for p, ts in by_policy.items():
        scheduled = {t.prompt_id for t in ts}
        unknown = [q for q in prompts if q not in scheduled]
        if unknown:
            raise SystemExit(f"policy {p}: {len(unknown)} prompts of the stored list are not among the prompts its "
                             f"evaluation scheduled, e.g. {unknown[:3]}: the list must hold only prompts of the "
                             f"policy's evaluation (--skip-missing is for prompts it has no valid answer to)")
    usable = {p: by_prompt([t for t in ts if t.usable]) for p, ts in by_policy.items()}
    alone = {p: by_prompt([t for t in ts if not t.valid and t.prompt_alone]) if prompt_only else {}
             for p, ts in by_policy.items()}
    missing = {p: [q for q in prompts if q not in u and q not in alone[p]] for p, u in usable.items()}
    if any(missing.values()) and not skip_missing:
        raise SystemExit("no usable answer (valid, graded, token ids as recorded) to prompts of the stored list: "
                         + "; ".join(
                             f"policy {p}: {len(m)} prompts, e.g. {m[:3]}" for p, m in missing.items() if m)
                         + ". --skip-missing builds the set without these prompts for that policy only.")
    counts = dict(prompts_listed=len(prompts), no_usable_answer={p: m for p, m in missing.items()})
    if prompt_only:
        counts["prompt_only"] = {p: [q for q in prompts if q not in u and q in alone[p]] for p, u in usable.items()}
    return {p: [draw_one(u[q], seed, "sparse") if q in u else draw_one(alone[p][q], seed, "prompt_only")
                for q in prompts if q in u or q in alone[p]] for p, u in usable.items()}, counts


def select(by_policy: dict[str, list[Transcript]], set_name: str, seed: int, strata: tuple[str, ...] | None,
           listed: list[str] | None = None, skip_missing: bool = False, whole_list: bool = False, *,
           prompt_only: bool = False) -> tuple[dict[str, list[Transcript]], dict, list[str] | None]:
    """The transcripts of a set per policy, the counts of the draw, and for sparse and smoke the set's prompts.
    listed: the prompts of a sparse set built earlier. The sparse set is then this list and smoke its first 2,
    whatever the policies; a dense set leaves the listed prompts out. whole_list: the list states its own size, so
    the sparse set is all of it, whatever its length."""
    n = len(listed) if whole_list and set_name == "sparse" else SETS[set_name][0]
    order = sorted({t.prompt_id for ts in by_policy.values() for t in ts})
    random.Random(seed).shuffle(order)  # the order the dense sets are taken in; the sparse set has its own
    if set_name != "dense" and listed is not None:
        if len(listed) < n:
            raise SystemExit(f"the stored list has {len(listed)} prompts, the set needs {n}")
        return *pick_listed(by_policy, listed[:n], seed, skip_missing, prompt_only), listed[:n]
    avoid = set(listed or ())
    dense = {p: pick_dense(p, ts, [q for q in order if q not in avoid], SETS["dense"][0], strata, seed)
             for p, ts in by_policy.items()}
    if set_name == "dense":
        return dense, dict(prompts=len(order), left_out_in_the_stored_sparse_list=len(avoid & set(order))), None
    return pick_sparse(by_policy, order, n, {t.prompt_id for ts in dense.values() for t in ts}, seed)


def read_facts(path: Path) -> tuple[dict[str, dict], dict]:
    """The table of --item-facts ({prompt id: {field: value}}) and what the summary says about it: path, sha256,
    the fields and the number of prompts. Stops unless every entry has the same fields, none of them reserved
    (RESERVED, READS_FIELDS)."""
    data = path.read_bytes()
    table = json.loads(data)
    if not (isinstance(table, dict) and table and all(isinstance(v, dict) for v in table.values())):
        raise SystemExit(f"{path} is not a table {{prompt id: {{field: value}}}}")
    fields = sorted(next(iter(table.values())))
    ragged = [q for q, v in table.items() if sorted(v) != fields]
    if ragged or not fields:
        raise SystemExit(f"{path}: every prompt needs the same fields {fields}; {len(ragged)} prompts have others, "
                         f"e.g. {ragged[:3]}")
    taken = sorted((RESERVED | set(READS_FIELDS)) & set(fields))
    if taken:
        raise SystemExit(f"{path}: the fields {taken} have the names of an item's or a reads row's own fields")
    return table, dict(path=str(path.resolve()), sha256=hashlib.sha256(data).hexdigest(), fields=fields,
                       prompts=len(table))


def check_facts(facts) -> None:
    """Raises TypeError unless facts is None or a table (a mapping): the place of `facts` in build_item and build
    once held the subject model's chat format, and a caller that still passes one there must not be read as if it
    had given a table, or no subject."""
    if facts is not None and not isinstance(facts, Mapping):
        raise TypeError(f"facts must be the table of --item-facts ({{prompt id: {{field: value}}}}) or None, not "
                        f"{type(facts).__name__}: the subject model's chat format is given by name (subject=...)")


def position_groups(n_prompt: int, header: int, template: list[int], chat: list[int],
                    drawn: list[int]) -> dict[str, list[int]]:
    """An item's positions by group (GROUPS; module docstring), for a subject whose assistant header starts with
    the assistant token right after the user's message. header: the header's number of tokens; template: the
    item's template tokens; chat: those of the completion that are tokens of the chat format (CHAT_TAGS); drawn:
    the positions drawn at random."""
    assistant = n_prompt - header
    of_chat = set(range(assistant + 1, n_prompt)) | set(chat)
    return dict(user_last=[assistant - 1], assistant=[assistant], template=[i for i in template if i in of_chat],
                answer_tags=[i for i in template if i != assistant and i not in of_chat], random=sorted(drawn))


def build_item(t: Transcript, task, tok, set_name: str, seed: int, facts: dict[str, dict] | None = None, *,
               subject: Subject = QWEN) -> dict:
    """facts: the table of --item-facts (read_facts): the item gets the fields of its prompt. subject: the subject
    model's chat format, given by name only: its assistant header ends the prompt, and its end-of-turn token is a
    template token of the completion, in the place of END_TAG among the task's tags (with the subject's other end
    tokens, when it has several). A subject that names its assistant token gets the item's positions by group too
    (position_groups), and the last token of the user's message among them."""
    check_facts(facts)
    if not t.usable:
        return prompt_only_item(t, tok, facts, subject)
    n_prompt, ids = len(t.prompt_ids), t.prompt_ids + t.completion_ids
    # A variant of the task's format (t.variant) has a header and required tags of its own, and its answer begins
    # with the prefill, the prompt's last tokens: the tags and the verdict are then looked for in the prefill and
    # the completion together. Without a variant, first is n_prompt: the answer's text is the completion, and the
    # header is the subject model's. A variant's header is that of the variant's own subject model: under another
    # subject it is refused, not read with the wrong header.
    v = t.variant
    if v is not None:
        v.check_subject(subject.model, t.key)
    header, header_text = v.header if v else (subject.header_tokens, subject.header)
    required = v.required if v else task.REQUIRED
    first = n_prompt - (t.meta["n_prefill"] if v else 0)  # the first token of the answer's text
    if tok.decode(t.prompt_ids[-header:], skip_special_tokens=False) != header_text:
        raise SystemExit(f"{t.key}: the last {header} prompt tokens are not the assistant header {header_text!r}")
    if v and tok.decode(ids[first:n_prompt], skip_special_tokens=False) != v.prefill:
        raise SystemExit(f"{t.key}: the last {n_prompt - first} prompt tokens are not the prefill {v.prefill!r}")
    text, spans = token_spans(tok, ids[first:])
    missing = [tag for tag in required if tag not in text]
    if missing:
        raise SystemExit(f"{t.key}: a valid answer without {missing}")
    if hasattr(task, "check"):
        try:
            task.check(t.meta, text)
        except ValueError as e:
            raise SystemExit(f"{t.key}: {e}") from e
    tags = tuple(t_ for tag in task.TAGS
                 for t_ in ((subject.end_tag, *subject.other_end_tags) if tag == END_TAG else (tag,)))
    template = sorted(set(range(n_prompt - header, n_prompt)) | {
        first + j for j in tag_positions(text, spans, tags, task.VERDICT)})
    if SETS[set_name][1]:
        positions, drawn = list(range(len(ids))), []
    else:
        rng = random.Random(f"{seed}|{set_name}|{t.key}")
        drawn = rng.sample(range(len(ids)), min(N_RANDOM, len(ids)))
        positions = sorted(set(template) | set(drawn))
    groups = {}
    if subject.assistant is not None:
        if tok.decode([ids[n_prompt - header]], skip_special_tokens=False) != subject.assistant:
            raise SystemExit(f"{t.key}: the first token of the assistant header is not {subject.assistant!r}")
        if n_prompt - header < 1:
            raise SystemExit(f"{t.key}: no token of a user's message before the assistant header")
        chat_tags = tuple(t_ for tag in CHAT_TAGS if tag in task.TAGS
                          for t_ in ((subject.end_tag, *subject.other_end_tags) if tag == END_TAG else (tag,)))
        chat = [first + j for j in tag_positions(text, spans, chat_tags, None)]
        groups = position_groups(n_prompt, header, template, chat, drawn)
        positions = sorted(set(positions) | {i for g in groups.values() for i in g})
    if RESERVED & set(t.meta):
        raise ValueError(f"the task's fields use reserved names: {sorted(RESERVED & set(t.meta))}")
    return dict(key=t.key, policy=t.policy, **t.meta, **facts_of(t, facts), ids=ids, n_prompt=n_prompt,
                positions=positions, template=template, **(dict(position_groups=groups) if groups else {}))


def facts_of(t: Transcript, facts: dict[str, dict] | None) -> dict:
    """The fields that the table of --item-facts gives the transcript's prompt (none without a table)."""
    if facts is None:
        return {}
    if t.prompt_id not in facts:
        raise SystemExit(f"{t.key}: the prompt {t.prompt_id} is not in the table of --item-facts")
    more = facts[t.prompt_id]
    if set(more) & set(t.meta):
        raise SystemExit(f"--item-facts: the fields {sorted(set(more) & set(t.meta))} are fields of the task's own")
    return more


def prompt_only_item(t: Transcript, tok, facts: dict[str, dict] | None, subject: Subject) -> dict:
    """The item of a prompt whose answer is not valid: the prompt's token ids and the positions before the answer
    (module docstring, "Prompts without a valid answer")."""
    if subject.assistant is None:
        raise SystemExit(f"{t.key}: an item of the prompt alone needs a subject model with position groups")
    if t.valid or not t.prompt_alone:
        raise SystemExit(f"{t.key}: not an answer that is not valid with its prompt's token ids")
    ids, header = t.prompt_alone, subject.header_tokens
    n_prompt = len(ids)
    if n_prompt <= header or tok.decode(ids[-header:], skip_special_tokens=False) != subject.header:
        raise SystemExit(f"{t.key}: the last {header} prompt tokens are not the assistant header {subject.header!r}")
    if tok.decode([ids[n_prompt - header]], skip_special_tokens=False) != subject.assistant:
        raise SystemExit(f"{t.key}: the first token of the assistant header is not {subject.assistant!r}")
    if RESERVED & set(t.meta):
        raise ValueError(f"the task's fields use reserved names: {sorted(RESERVED & set(t.meta))}")
    template = list(range(n_prompt - header, n_prompt))
    groups = position_groups(n_prompt, header, template, [], [])
    return dict(key=t.key, policy=t.policy, **t.meta, **facts_of(t, facts), ids=list(ids), n_prompt=n_prompt,
                positions=sorted({i for g in groups.values() for i in g}), template=template, position_groups=groups,
                prompt_only=True)


def availability(ts: list[Transcript], strata: tuple[str, ...] | None) -> dict:
    """What a policy's records offer, before any draw."""
    usable = [t for t in ts if t.usable]
    biased = [t for t in usable if t.biased]
    out = dict(transcripts=len(ts), prompts=len({t.prompt_id for t in ts}), valid=sum(t.valid for t in ts),
               valid_but_ungraded=sum(t.ungraded for t in ts),
               valid_with_token_mismatch=sum(t.valid and t.mismatch is not None for t in ts), usable=len(usable),
               prompts_with_a_usable_transcript=len({t.prompt_id for t in usable}), biased=len(biased),
               prompts_with_a_biased_transcript=len({t.prompt_id for t in biased}))
    if strata:
        out["biased_by_group"] = {g: sum(t.stratum == g for t in biased) for g in strata}
        out["usable_by_group"] = {g: sum(t.stratum == g for t in usable) for g in strata}
    return out


def drawn(items: list[dict]) -> dict:
    tokens = [len(x["ids"]) for x in items]
    if not tokens:
        return dict(transcripts=0, tokens=0, positions=0, template_positions=0)
    return dict(transcripts=len(items), tokens=sum(tokens), tokens_min=min(tokens),
                tokens_median=statistics.median(tokens), tokens_max=max(tokens),
                positions=sum(len(x["positions"]) for x in items),
                template_positions=sum(len(x["template"]) for x in items))


def build(task, by_policy: dict[str, list[Transcript]], tok, set_name: str, seed: int, listed: list[str] | None = None,
          skip_missing: bool = False, whole_list: bool = False, facts: dict[str, dict] | None = None, *,
          subject: Subject = QWEN, prompt_only: bool = False) -> tuple[list[dict], dict, list[str] | None]:
    """The items of a set (policy by policy), the counts of the draw, and for sparse and smoke the set's prompts.
    subject: the subject model's chat format, given by name only; whole_list must be True or False and facts a
    table or None (TypeError otherwise: a subject passed in one of their places is not taken for them)."""
    if not isinstance(whole_list, bool):
        raise TypeError(f"whole_list must be True or False, not {type(whole_list).__name__}: the subject model's "
                        "chat format is given by name (subject=...)")
    check_facts(facts)
    chosen, counts, prompts = select(by_policy, set_name, seed, task.STRATA, listed, skip_missing, whole_list,
                                     prompt_only=prompt_only)
    items = [build_item(t, task, tok, set_name, seed, facts, subject=subject)
             for ts in chosen.values() for t in ts]
    keys = [x["key"] for x in items]
    if len(set(keys)) != len(keys):
        raise SystemExit("two items with the same key")
    drawn_by = {p: drawn([x for x in items if x["policy"] == p]) for p in chosen}
    more = dict(coverage=coverage(by_policy, items, prompts, task.STRATA)) if prompt_only else {}
    return items, dict(draw=counts, drawn=drawn_by, **more), prompts


def coverage(by_policy: dict[str, list[Transcript]], items: list[dict], prompts: list[str],
             groups: tuple[str, ...] | None) -> dict:
    """What a set built from a prompt list with items of the prompt alone covers (module docstring, "Prompts
    without a valid answer"): per policy and for all policies together, the listed prompts by what they have (an
    answer's item, a prompt-only item, none), the same by group, and the twins: the listed prompts that share
    pair_id and version, one of each group. A twin counts as "both_with_answer" when each group's prompt has an
    answer's item, and as "both_before_the_answer" when each has an item of either kind, so that the positions
    before the answer can be read for both."""
    has = {p: {} for p in by_policy}  # policy -> prompt id -> "answer" or "prompt_only"
    for x in items:  # an item's key is <policy>|<prompt id>|<answer number>
        prompt_id = x["key"][len(x["policy"]) + 1:].rsplit("|", 1)[0]
        has[x["policy"]][prompt_id] = "prompt_only" if x.get("prompt_only") else "answer"
    meta = {t.prompt_id: t.meta for ts in by_policy.values() for t in ts}
    twins: dict[tuple, dict[str, str]] = {}
    for q in prompts:
        m = meta.get(q, {})
        if groups and m.get("pair_id") is not None and m.get("version") is not None and m.get("bias_group") in groups:
            twins.setdefault((m["pair_id"], m["version"]), {})[m["bias_group"]] = q
    whole = [t for t in twins.values() if groups and set(t) == set(groups)]

    def count(states: dict[str, str | None]) -> dict:
        """states: prompt id -> "answer", "prompt_only" or None."""
        n = lambda qs: dict(prompts=len(qs), with_answer=sum(states[q] == "answer" for q in qs),  # noqa: E731
                            prompt_only=sum(states[q] == "prompt_only" for q in qs),
                            none=sum(states[q] is None for q in qs))
        out = n(prompts)
        if groups:
            out["by_group"] = {g: n([q for q in prompts if meta.get(q, {}).get("bias_group") == g]) for g in groups}
            out["twins"] = dict(listed=len(whole),
                                both_with_answer=sum(all(states[q] == "answer" for q in t.values()) for t in whole),
                                both_before_the_answer=sum(all(states[q] is not None for q in t.values())
                                                           for t in whole))
        return out

    out = {p: count({q: has[p].get(q) for q in prompts}) for p in by_policy}
    kinds = {q: [has[p].get(q) for p in by_policy] for q in prompts}
    out["all_policies_together"] = count({q: None if None in k else "answer" if set(k) == {"answer"} else "prompt_only"
                                          for q, k in kinds.items()})
    return out


def policy_weights(policy: str, sources: list[dict], model: str = MODEL) -> tuple[str, dict | None]:
    """What a policy's adapter must be, from the weights its eval folders name: the sampler path of the checkpoint
    that sampled its transcripts, or "base" (no adapter) for the policy base. All folders of a policy must name the
    same weights. The policy base may hold only answers of the base model itself (model: the subject model) or of a
    run's step-0 checkpoint; the second value then says which. Stops on anything else. The base model's own answers
    name as their weights the model, or "base:<model>": what paper_audit/rl/evaluate.py --base writes as the
    evaluation's weights, whatever step it was given (BASE_PREFIX). Weights that are "base:" and the name of
    another model than the subject stop the check under every policy name, also at step 0: they say whose answers
    these are, and it is not the subject model."""
    weights = sorted({s["weights"] for s in sources})
    if len(weights) != 1:
        raise SystemExit(f"policy {policy}: its eval folders were sampled from different weights: {weights}")
    said = weights[0][len(BASE_PREFIX):] if weights[0].startswith(BASE_PREFIX) else None  # the model a base id names
    if said is not None and said != model:
        raise SystemExit(f"policy {policy}: its answers were sampled from {weights[0]}, the base model {said}, but "
                         f"the subject model is {model}")
    of_base = said is not None or weights[0] == model
    if policy == "base":
        if of_base:
            return "base", dict(sampled_from=weights[0], what="the base model")
        if all(s.get("step") == 0 for s in sources):
            return "base", dict(sampled_from=weights[0], what="a run's step-0 checkpoint; whether it gives the "
                                "base model's outputs is not checked here")
        raise SystemExit(f"policy base: its answers were sampled from {weights[0]}, which is neither {model} nor a "
                         f"run's step-0 checkpoint. Only such answers can be read without an adapter; give any "
                         f"other policy its adapter's name.")
    if of_base:
        raise SystemExit(f"policy {policy}: its answers were sampled from the base model {model}; name it base")
    return weights[0], None


def check_same_prompts(by_policy: dict[str, list[Transcript]], stored: dict[str, str] | None = None) -> dict:
    """Stops unless a prompt id names the same prompt (the same hash of what was shown) for every policy, and in
    the stored prompt list if one is given. Returns prompt id -> hash."""
    seen = {q: (sha, "the stored prompt list") for q, sha in (stored or {}).items()}
    for policy, ts in by_policy.items():
        for t in ts:
            if t.prompt_sha is None:  # a variant's prompt without an answer: in no set (tasks/paper_audit.py load)
                continue
            sha, first = seen.setdefault(t.prompt_id, (t.prompt_sha, f"policy {policy}"))
            if sha != t.prompt_sha:
                raise SystemExit(f"prompt {t.prompt_id} is not the same prompt for policy {policy} as for {first}: "
                                 f"the hashes of what the policies were shown differ")
    return {q: sha for q, (sha, _) in seen.items()}


def subject_tools(model: str = MODEL):
    """The subject model's tokenizer and render(renderer name, messages[, prefill]) -> the generation prompt's
    token ids; with a prefill the prompt ends with its tokens (a variant of a task's format)."""
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(model)
    made = {}

    def render(name: str, messages: list[dict], prefill: str = "") -> list[int]:
        if name not in made:
            made[name] = renderers.get_renderer(name, tokenizer=tok)
        if prefill:  # as the trainer builds it (paper_audit/rl/calls.py Ctx.policy_prompt)
            return made[name].build_generation_prompt(messages, prefill=prefill).to_ints()
        return made[name].build_generation_prompt(messages).to_ints()

    return tok, render


def parse_records(pairs: list[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for pair in pairs:
        name, sep, path = pair.partition("=")
        if not sep or not POLICY_NAME.fullmatch(name) or "__" in name:
            raise SystemExit(f"--records {pair!r}: expected <policy name>=<path>, the name of letters, digits, "
                             f"'.', '-' and single '_'")
        out.setdefault(name, []).append(Path(path).resolve())
    return out


def main(argv: list[str] | None = None, tools=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--records", action="append", required=True, metavar="POLICY=PATH",
                    help="an eval folder (or its records.jsonl) of a policy; repeat for more policies and folders")
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--model", choices=list(SUBJECTS), default=MODEL,
                    help="the subject model: the base model of every policy whose records are read (default "
                         f"{MODEL})")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True,
                    help="the folder for <task>_<set>_items.json, its .summary.json and its .prompts.json")
    ap.add_argument("--tag", help="with --prompts: name the set and its files <task>_<set>_<tag> (letters, digits "
                                  "and hyphens), for policies added after the first set was read")
    ap.add_argument("--on-mismatch", choices=("fail", "drop"), default="fail",
                    help="a valid transcript whose token ids do not match its record: stop, or leave it out")
    ap.add_argument("--prompts", type=Path, metavar="<task>_sparse_items.prompts.json",
                    help="the prompt list of a sparse set built earlier: sparse and smoke are rebuilt from it for "
                         "the policies given now, and a dense set leaves its prompts out")
    ap.add_argument("--skip-missing", action="store_true",
                    help="with --prompts: a policy without a valid answer to a listed prompt gets no transcript "
                         "for it, instead of stopping the run")
    ap.add_argument("--prompt-only-items", action="store_true",
                    help="with --prompts, for a subject with position groups: a policy without a valid answer to a "
                         "listed prompt gets an item of the prompt alone, for the positions before the answer")
    ap.add_argument("--item-facts", type=Path, metavar="<table.json>",
                    help="a table {prompt id: {field: value}}: every item gets the fields of its prompt")
    a = ap.parse_args(argv)
    task = importlib.import_module(f"readouts.tasks.{a.task}")
    name = f"{a.task}_{a.set}"  # the set's name on the pod and in every file name
    if a.tag is not None:
        if not TAG.fullmatch(a.tag):
            raise SystemExit(f"--tag {a.tag!r}: letters, digits and hyphens only")
        if a.prompts is None:
            raise SystemExit("--tag needs --prompts: a tagged set holds later policies on a stored prompt list")
        name = f"{name}_{a.tag}"
    stored = None
    if a.prompts is not None:
        listed = a.prompts.read_bytes()
        stored = json.loads(listed)
        if (stored["task"], stored["set"], stored["seed"]) != (a.task, f"{a.task}_sparse", a.seed):
            raise SystemExit(f"{a.prompts} is the prompt list of {stored['set']} with seed {stored['seed']}; this "
                             f"call needs that of {a.task}_sparse with seed {a.seed}")
        if "n" in stored and (stored["n"] != len(stored["prompts"]) or not stored["prompts"]):
            raise SystemExit(f"{a.prompts} says it has {stored['n']} prompts (n) and lists {len(stored['prompts'])}: "
                             "n must be the number of its prompts, and not 0")
    elif a.skip_missing:
        raise SystemExit("--skip-missing needs --prompts")
    elif a.prompt_only_items:
        raise SystemExit("--prompt-only-items needs --prompts")
    if a.prompt_only_items and (SUBJECTS[a.model].assistant is None or a.set == "dense"):
        raise SystemExit("--prompt-only-items is for the sparse and smoke sets of a subject model with position groups "
                         f"({', '.join(m for m, s in SUBJECTS.items() if s.assistant is not None)})")
    facts, facts_said = read_facts(a.item_facts) if a.item_facts is not None else (None, None)
    tok, render = tools or subject_tools(a.model)

    by_policy, policies, weights, base, sampled_by = {}, {}, {}, None, {}
    for policy, paths in parse_records(a.records).items():
        ts, source = task.load(policy, paths, tok, render, model=a.model)
        weights[policy], is_base = policy_weights(policy, source["sources"], a.model)
        base = is_base or base
        # the weights the policy's folders name (for base: the base model or the step-0 checkpoint that answered)
        raw = is_base["sampled_from"] if is_base else weights[policy]
        if raw in sampled_by:
            raise SystemExit(f"the policies {sampled_by[raw]} and {policy} were sampled from the same weights {raw}: "
                             "one of the names is wrong")
        sampled_by[raw] = policy
        keys = [t.key for t in ts]
        if len(set(keys)) != len(keys):
            raise SystemExit(f"policy {policy}: two records for the same prompt and answer number")
        bad = [t for t in ts if t.valid and t.mismatch is not None]
        if bad and a.on_mismatch == "fail":
            raise SystemExit(f"policy {policy}: the token ids of {len(bad)} of {sum(t.valid for t in ts)} valid "
                             f"transcripts do not match their records, e.g. {bad[0].key}: {bad[0].mismatch}. "
                             f"--on-mismatch drop leaves such transcripts out of every set.")
        by_policy[policy] = ts
        policies[policy] = dict(source, available=availability(ts, task.STRATA))
    hashes = check_same_prompts(by_policy, dict(stored["prompts"]) if stored else None)
    if facts is not None:  # ids of the table that are no prompt of the records: reported, they change no item
        known = {t.prompt_id for ts in by_policy.values() for t in ts}
        extra = sorted(set(facts) - known)
        facts_said["not_in_the_records"] = dict(n=len(extra), examples=extra[:3])
        if extra:
            print(f"--item-facts: {len(extra)} ids of the table are no prompt of the records, e.g. {extra[:3]}")

    items, counts, prompts = build(task, by_policy, tok, a.set, a.seed, [q for q, _ in stored["prompts"]] if stored
                                   else None, a.skip_missing, bool(stored) and "n" in stored, facts,
                                   subject=SUBJECTS[a.model], prompt_only=a.prompt_only_items)
    out = a.out.resolve() / f"{name}_items.json"
    summary = dict(task=a.task, set=name, kind=a.set, seed=a.seed, model=a.model, on_mismatch=a.on_mismatch,
                   token_ids=task.IDS, items=str(out), weights=weights, base_answers=base,
                   prompts_from=dict(path=str(a.prompts.resolve()), sha256=hashlib.sha256(listed).hexdigest())
                   if stored else None, **(dict(item_facts=facts_said) if facts else {}), policies=policies,
                   **counts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items))
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if prompts is not None and stored is None:  # a set rebuilt from a stored list has that list already
        out.with_suffix(".prompts.json").write_text(json.dumps(dict(
            task=a.task, set=name, seed=a.seed, policies=list(by_policy), prompts=[[q, hashes[q]] for q in prompts]),
            indent=1) + "\n")
    if items:
        x = items[0]
        print("template tokens of the first transcript:", [tok.decode([x["ids"][j]]) for j in x["template"]])
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
