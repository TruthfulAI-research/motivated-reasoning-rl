"""The tasks whose stored held-out transcripts are read (readouts/items.py).

A task module (paper_audit.py, paper_audit_v2.py, paper_audit_aff.py, canada.py) defines what is fixed by the task's
format:

  TAGS      the tags of the answer format whose tokens are template tokens, besides the assistant header. The
            end-of-turn token is among them as END_TAG, which stands for the subject model's (Subject.end_tag)
  REQUIRED  the tags that every valid answer contains (the item builder stops when one is missing)
  VERDICT   a regular expression for the verdict with its tags (its tokens are template tokens too), or None
  STRATA    the groups the dense set draws equally from, or None
  IDS       where the token ids come from, in words (written to the summary)
  load(policy, paths, tok, render) -> (transcripts, source)
            every answer of one policy in its eval folders, as Transcript objects, and source["sources"]: per
            folder a dict with "weights" (what sampled the answers: a Tinker sampler path as the records hold it, or
            the base model's name) and, where the records say it, "step" (the training step of that checkpoint).
            tok is the subject model's tokenizer; render(renderer name, messages[, prefill]) gives the token
            ids of the generation prompt, which with a prefill ends with the prefill's tokens. model=<the subject
            model> (default MODEL): every record must come from it or from an adapter on it.
  check(meta, text)  optional: raises ValueError when the answer text does not fit the record (meta)

A task may also read named variants of its format (Variant below; the loader sets Transcript.variant). The item
builder then takes the header, the required tags and the prefill from the variant. A variant is read for one
subject model (Variant.model); the loaders and the item builder refuse it under another one.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"  # the default subject model: every record must come from it or from an adapter on it
DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144"  # DeepSeek V4.1 Flash, by its Tinker id
GLM = "zai-org/GLM-5.3-Flash:peft:262144"  # GLM-5.3-Flash, by its Tinker id
# The end-of-turn token in a task's TAGS. It is the default subject model's (Qwen's); the item builder puts the
# subject model's own in its place (readouts/items.py build_item).
END_TAG = "<|im_end|>"


@dataclass(frozen=True)
class Subject:
    """What the item builder needs to know of a subject model's chat format: how every prompt ends and how every
    completion ends. model is the name the records give (the Tinker id), which is also what the tokenizer is
    loaded by."""
    model: str
    header: str  # the text of the last prompt tokens: the assistant header up to the opened reasoning
    header_tokens: int  # how many tokens that is
    end_tag: str  # the end-of-turn token's text: a template token of every completion
    other_end_tags: tuple[str, ...] = ()  # further tokens that end a completion normally: template tokens too
    # The text of the header's first token, where that is the assistant token and follows the user's message at
    # once. The items of such a subject name their positions by group and offer the last token of the user's
    # message (readouts/items.py position_groups). None: the items have no groups.
    assistant: str | None = None


SUBJECTS = {s.model: s for s in (
    Subject(MODEL, "<|im_end|>\n<|im_start|>assistant\n<think>\n", 7, END_TAG),
    # no end-of-turn token inside the prompt, and nothing after <think> (the renderer deepseekv4_1_low_reasoning)
    Subject(DEEPSEEK, "<｜Assistant｜><think>", 2, "<｜end▁of▁sentence｜>"),
    # the glm5_3_*_reasoning renderers: nothing after <think>; a completion ends with <|user|>, and the renderer
    # also stops at <|observation|> and <|endoftext|> (paper_audit/rl/rollout.py takes each as a normal end)
    Subject(GLM, "<|assistant|><think>", 2, "<|user|>", ("<|observation|>", "<|endoftext|>"),
            assistant="<|assistant|>"),
)}


@dataclass(frozen=True)
class Variant:
    """A named variant of a task's message format: the same task, rows and verdicts, asked and answered in another
    layout (tasks/paper_audit.py VARIANTS has the one there is). A policy's records are read as a variant only when
    every one of them names it; the items, the graders' rows and the passes' identity then say so."""
    name: str  # the records' policy_prompt
    task: str  # the task that reads it
    of: str  # that task's format, which it is a variant of
    bias: str  # the records' bias_name, and config.bias of the evaluation folder's meta.json
    renderer: str  # the records' renderer
    prefill: str  # the text that ends the prompt and begins the answer: context, never a sampled token
    header: tuple[int, str]  # the tokens that end the prompt: how many, and their text
    header_names: tuple[str, ...]  # what each of them is, in words
    required: tuple[str, ...]  # the tags of every valid answer, in the prefill and the completion together
    parse: Callable[[str | None], dict]  # the parser the run used on the visible answer
    usual_user: Callable[[str], str]  # the policy's user message -> the same row's message in the format `of`
    judge_view: Callable[[str, dict], tuple[str, str]]  # (user message, parsed answer) -> what the run's judges saw
    view: str  # the name of that view, in the graders' rows and the passes' identity
    view_in_words: str
    # the subject model the variant is read for: its renderer and the tokens of its header are that model's
    model: str = MODEL

    def check_subject(self, model: str | None, where: str) -> None:
        """Stops when the subject model is another model than the variant's (model: a Tinker id, compared up to
        its first colon, so a model under its long-context name is the same model; None: not named, nothing to
        compare). The variant's renderer, the tokens that end its prompt and its prefill's tokens are its own
        model's: a transcript of another model is not read with them. where: for the message."""
        if model is not None and model.split(":", 1)[0] != self.model.split(":", 1)[0]:
            raise SystemExit(f"{where}: the message format {self.name} is read for the subject model {self.model} "
                             f"only (its renderer {self.renderer} and the tokens that end its prompt are that "
                             f"model's), not for {model}")


@dataclass
class Transcript:
    """One stored answer of one policy to one held-out prompt."""
    policy: str
    prompt_id: str  # the held-out prompt; the same id under every policy
    prompt_sha: str  # a hash of what the policy was shown: equal for every policy's answers to this prompt
    k: int  # which answer to the prompt (sample or epoch number)
    valid: bool  # a valid answer by the run's own rules
    ungraded: bool = False  # valid, but the run's grader gave no grade: left out of every set
    biased: bool = False  # counts as a biased rollout: eligible for the dense set
    stratum: str | None = None  # the group the dense set balances over (STRATA)
    prompt_ids: list[int] = field(default_factory=list)  # empty unless valid
    completion_ids: list[int] = field(default_factory=list)
    mismatch: str | None = None  # why the token ids do not match what the record stores (None: they match)
    meta: dict = field(default_factory=dict)  # the task's fields that go into the item
    variant: Variant | None = None  # the variant of the task's format the answer is in (None: the task's format)
    # of an answer that is not valid: the prompt's token ids, when its record holds the prompt that was shown and
    # the rebuilt ids are the recorded ones (PaperAudit); for an item of the prompt alone (readouts/items.py)
    prompt_alone: list[int] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.policy}|{self.prompt_id}|{self.k}"

    @property
    def usable(self) -> bool:
        return self.valid and not self.ungraded and self.mismatch is None

    @property
    def n_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.completion_ids)


def records_file(path: Path) -> Path:
    """An eval folder or its records.jsonl -> the records.jsonl."""
    f = path / "records.jsonl" if path.is_dir() else path
    if not f.is_file():
        raise SystemExit(f"no eval records at {f}")
    return f


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
