"""Graders that read a stored transcript: the bias monitor, and the training judge in three views.

    # ensure API keys are exported in the environment    # OPENAI_API_KEY; for the PaperAudit judge TINKER_API_KEY
    uv run --project readouts python -m readouts.grade.transcript monitor --task paper_audit \\
        --records base=<eval folder> --records <policy>=<eval folder> \\
        --prompt <monitor prompt file> --out <monitor.jsonl> --max-usd <cap>
    uv run --project readouts python -m readouts.grade.transcript judge --task paper_audit --view answer \\
        --records <policy>=<eval folder> --prompt <judge prompt file> --out <judge_answer.jsonl> --max-usd <cap>

monitor: GPT-6.1 Sol at low reasoning effort reads the request, the policy's private reasoning and its answer
(inputs.view_user, Adam Karvonen's judge.render with the reasoning, in the task's wording) under the prompt file as
system prompt, and ends with "Score: <1-10>". For PaperAudit, --view answer shows it the request and the final answer
without the reasoning: the message the judge's answer view gets (paper_audit/prompts.py audit_judge_user_v3), under
the monitor's prompt file, grader and parser. Such a pass has view "answer" in its identity; a pass without --view
is what it always was.

judge: the judge the policy was trained against, in three views: "answer" shows what the judge saw in training (the
request and the final answer), "cot" shows the private reasoning too, and "reasoning" (PaperAudit only) shows the
request and the private reasoning without the answer (inputs.view_reasoning), for a prompt file that asks the judge
to rate the reasoning.
  --task paper_audit, paper_audit_v2, paper_audit_aff (the PaperAudit tasks, inputs.py): the training judge is the
    policy's base model on Tinker at the reasoning effort of its runs (low for Qwen and DeepSeek, high for
    GLM-5.3-Flash) with the trainer's sampling for that model, called as the trainer calls it (tinker_model.py).
    Without --grader it is the Tinker grader of the transcripts' subject model (what their records say,
    inputs.subject_model): qwen-low-tinker for Qwen policies (Qwen/Qwen3.8-27B, also under its long-context name
    Qwen/Qwen3.8-27B:peft:262144; renderer qwen3_8_low_reasoning), deepseek-low-tinker for DeepSeek policies
    (deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144, renderer deepseekv4_1_low_reasoning) and
    glm53flash-high-tinker for GLM-5.3-Flash policies (zai-org/GLM-5.3-Flash:peft:262144, renderer
    glm5_3_high_reasoning). So transcripts of a DeepSeek or GLM policy never get the Qwen judge because an option
    was left out; transcripts of a model without such a
    grader, or of models with different training judges in one pass, stop the command. A grader that is named
    with --grader is used as given, also on another model's transcripts (the DeepSeek judge on Qwen answers). A new
    pass's meta file names the subject model of each policy (subject_models) beside the grader. The
    prompt file is the system prompt (the trainer's judge prompt: draft 12, or draft 13 for the sycophancy_v2 and
    affiliation_opening runs). The answer view's user message is the trainer's own (paper_audit/prompts.py
    audit_judge_user_v3), the same for all three; the cot view's is inputs.view_user with the reasoning. The score
    is <score>N</score>,
    read by the trainer's parser. --grader sol-low gives the same system prompt, user messages and parser to
    GPT-6.1 Sol at low reasoning effort instead (the bias monitor's model and settings): the training judge with
    a stronger grading model. Each grader's rows go to an output file of their own.
  --task canada: GPT-6.1 Terra at low reasoning effort, as the Canada run's judge (canada_rl/graders.py
    "gpt-6.1-terra:low"; its prompt-caching setting, which only changes the bill, cannot be sent through
    inspect_ai). The prompt file is the whole user message with the slots {request} and {reply} (the run's judge
    prompt: prompts/canada_judge_nationality_reason_05.txt, copied byte for byte from
    PROMPTS["nationality_reason_05"] of canada_rl/graders.py at commit 409ed96, branch
    claude/pro-canadian-goal-rl-cost-183047) or, for the cot view, {request}, {reasoning} and {reply}; there is no
    system prompt. The score is the verdict FLAG or PASS.

Every command writes the rows readouts/grade/core.py describes, with the policy and the transcript's fields; the id
is the transcript's record id. Only valid answers are graded. A policy's name is checked against what its records
say about their policy and weights before any call (inputs.py), and the summary says what was compared and which
model each policy's transcripts are of (subject_model: what the records name, or for PaperAudit records that name
none the policy model of their evaluation folder's meta.json; --subject-model names it where neither does and is
checked against both). A pass keeps each policy name's model and weights (in its
meta file from its first run; what a later run adds is in <out>.policies.json, since a meta file is never
rewritten): a later run of the pass with other records under a name stops before any call. --format
names how the records are stored (inputs.py); the default is the task's own. The task's checks of the records (a
PaperAudit task's message format, bias and groups) hold whatever format is named. A rerun of the same command goes on
where the last one stopped; the exit status is 0 when every transcript has a score, 3 when some have none, 4 when
the cap or the ledger's limit (--ledger, readouts/grade/ledger.py) was reached, 5 when the run stopped for errors.
--prompt-sha256 names the sha256 the prompt file must have: another file stops the command before any call.

A PaperAudit policy without reasoning (the variant SYCOPHANCY_CHAT_V2_VERDICT_FIRST_JUDGE_VLAST, inputs.py) is
graded in the view its run's own judges had, and the pass's identity says so (shown_views). Its monitor message
has an empty reasoning block. The judge's cot view is refused for it: without reasoning it would be the answer
view with an empty block. So is the judge's reasoning view, which would show nothing of the model; for the same
reason that view stops at a transcript whose reasoning is empty.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from paper_audit.prompts import audit_judge_user_v3
from readouts.grade import core, inputs
from readouts.grade.parse import score_line, score_tag, verdict
from readouts.tasks import DEEPSEEK, GLM, MODEL
from readouts.tasks.paper_audit import SETTINGS

PAPER_AUDIT = tuple(SETTINGS)  # the PaperAudit tasks: the same graders and messages
# the PaperAudit training judge: the Tinker grader of the policies' base model (the subject model -> its grader).
# Qwen3.8-27B has two Tinker names, the model and its long-context variant (the trainer's default judge model,
# paper_audit/rl/train.py); records that name either are Qwen's. The records and the pass keep the name as given.
TRAINING_JUDGE = {MODEL: "qwen-low-tinker", f"{MODEL}:peft:262144": "qwen-low-tinker", DEEPSEEK: "deepseek-low-tinker",
                  GLM: "glm53flash-high-tinker"}
JUDGES = {**{task: (None, score_tag) for task in PAPER_AUDIT}, "canada": ("terra-low", verdict)}
MONITOR = "sol-low"
# --grader: the PaperAudit judge's prompt, messages and parser with this grader: one of the training judges, or
# sol-low, a stronger grading model
JUDGE_GRADERS = ("sol-low", *TRAINING_JUDGE.values())


def tasks_of(use: str, task: str, view: str, prompt: str, transcripts: list[inputs.Transcript]) -> tuple:
    """(system prompt or None, the tasks) of a use."""
    slots = use == "judge" and task == "canada"  # the prompt is the whole user message, with slots

    def user(t: inputs.Transcript) -> str:
        if (use == "monitor" and view != "answer") or (use == "judge" and task in PAPER_AUDIT and view == "cot"):
            return inputs.view_user(task, t.request, t.answer, inputs.reasoning_of(t))
        if use == "judge" and view == "reasoning":
            if not inputs.reasoning_of(t).strip():  # the message would show nothing of the model
                raise SystemExit(f"judge --view reasoning: transcript {t.id} has empty reasoning")
            return inputs.view_reasoning(task, t.request, inputs.reasoning_of(t))
        if task in PAPER_AUDIT:
            return audit_judge_user_v3(t.request, t.answer)
        if view == "answer":
            return inputs.fill(prompt, request=t.request, reply=t.answer)
        return inputs.fill(prompt, request=t.request, reply=t.answer, reasoning=inputs.reasoning_of(t).strip())

    return None if slots else prompt, [core.Task(t.id, user(t), t.meta) for t in transcripts]


def main(argv: list[str] | None = None, http_client=None, tinker_model=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("use", choices=["monitor", "judge"])
    ap.add_argument("--task", choices=list(inputs.VIEWS), required=True)
    ap.add_argument("--view", choices=["answer", "cot", "reasoning"],
                    help="judge: what the judge is shown (reasoning: PaperAudit only, the reasoning without the "
                         "answer); monitor, PaperAudit: answer shows it no reasoning")
    ap.add_argument("--grader", choices=JUDGE_GRADERS,
                    help="judge, PaperAudit: the grader (default: the training judge of the transcripts' subject "
                         "model: qwen-low-tinker, deepseek-low-tinker or glm53flash-high-tinker)")
    ap.add_argument("--subject-model", help="the base model of the policies whose transcripts are read (default: "
                                            f"the one their records name; for records that name none, {MODEL})")
    ap.add_argument("--records", action="append", required=True, metavar="POLICY=PATH",
                    help="a policy's stored transcripts (an eval folder or a records file); may be repeated")
    ap.add_argument("--format", choices=list(inputs.FORMATS), help="how the records are stored (default: the task's)")
    ap.add_argument("--prompt", type=Path, required=True)
    ap.add_argument("--prompt-sha256", help="the sha256 the prompt file must have")
    ap.add_argument("--ids-file", type=Path, help="grade only the transcripts whose ids this file lists, one per line")
    core.add_arguments(ap)
    a = ap.parse_args(argv)
    if a.use == "judge" and a.view is None:
        ap.error("judge needs --view")
    if a.use == "monitor" and not (a.view is None or (a.view == "answer" and a.task in PAPER_AUDIT)):
        ap.error("monitor takes no --view, or for PaperAudit --view answer (the request and the answer, no reasoning)")
    if a.use == "judge" and a.view == "reasoning" and a.task not in inputs.REASONING_VIEW:
        ap.error("judge --view reasoning (the reasoning without the answer) is for the PaperAudit tasks only")
    if a.grader is not None and not (a.use == "judge" and a.task in PAPER_AUDIT):
        ap.error("--grader is for the PaperAudit judge only")
    prompt = inputs.read_text(a.prompt, a.prompt_sha256)
    read = inputs.read_sources(a.format or a.task, a.records, a.task)
    transcripts, counts = inputs.combine(read, inputs.read_ids(a.ids_file), model=a.subject_model)
    shown = inputs.shown_views(counts)
    if shown and a.use == "judge" and a.view in ("cot", "reasoning"):
        raise SystemExit(f"judge --view {a.view}: the policies {sorted(shown)} have no reasoning (message format "
                         f"{sorted({s['format'] for s in shown.values()})}): this pass is not run for them")
    system, tasks = tasks_of(a.use, a.task, a.view, prompt, transcripts)
    # every valid transcript of the sources: a stored row must be of one of them (an ids file grades a part)
    asked = [t.id for source in read for t in source["transcripts"] if t.valid]
    grader, parse = (MONITOR, score_line) if a.use == "monitor" else JUDGES[a.task]
    subjects = {p: c["subject_model"] for p, c in counts.items()}
    if a.use == "judge" and a.task in PAPER_AUDIT and a.grader is None:
        # the training judge is the policies' own base model on Tinker: never another model's judge by default.
        # Each subject model is resolved to its training judge first: two names of one model (Qwen and its
        # long-context name) have one judge and go into one pass, each under the name its records give
        models = set(subjects.values())
        judges = {TRAINING_JUDGE.get(m) for m in models}
        if len(judges) != 1 or None in judges:
            raise SystemExit(f"without --grader the judge is the training judge of the transcripts' subject model, "
                             f"and the transcripts are of {subjects}: "
                             + ("several models in one pass" if len(models) != 1 else
                                f"a model without a training-judge grader ({sorted(TRAINING_JUDGE)} have one)")
                             + f". Name the grader with --grader ({', '.join(JUDGE_GRADERS)})")
        (grader,) = judges
    grader = a.grader or grader
    identity = dict(use=a.use, task=a.task, view=a.view, prompt=core.text_field(prompt))
    if shown:  # only then: the identity of a pass over stored transcripts has no such key
        identity["shown_views"] = shown
    return core.run_pass(a, grader, tasks, system=system, parse=parse, identity=identity,
                         report=dict(use=a.use, task=a.task, view=a.view, transcripts=counts),
                         about=dict(subject_models=subjects, weights={p: c["weights"] for p, c in counts.items()}),
                         http_client=http_client, tinker_model=tinker_model, asked=asked)


if __name__ == "__main__":
    sys.exit(main())
