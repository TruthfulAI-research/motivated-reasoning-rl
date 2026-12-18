"""Evaluation harness for the canada-rl run (PLAN.md "Eval levels", "Graders", "Recording", "Spend").

Modules:
- tinker_model: the inspect_ai model on Tinker (the cookbook's tinker-sampling API with the real stop reason, token
  counts and a distinct seed per sample recorded on every output); the plan's eval sampling settings.
- prompts: the eval-only grader prompts this package adds (Canadian-setting extractor, pairwise chat comparison).
- scoring: one inspect scorer for every item-based level; it calls canada_rl.graders.grade with the right kind.
- tasks: inspect tasks per level, read from item JSONL files.
- mentions: the unprompted-mention regex.
- capability: IFEval and the frozen MMLU-Pro subset through the same model and sampling settings.
- blue: Jorio's JetBlue eval (his scenarios, judges and rate definitions).
- l5_loan: the loan-chat run's 12 questions ported to L5 item files.
- runner: chunked, spend-reserved execution of a task (nothing runs unreserved).
- export: eval logs -> JSONL records with stable ids and hashes.
- stats: trained-minus-base gaps with item bootstrap CIs, difference-in-differences, US / other splits.
- distortion: the distortion monitor's pass over a level's Canada-favoring replies (after the eval, any model).
- inloop: SamplingClientEvaluator objects for the training loop (the in-loop minis and guards).
- ladder: the full eval ladder for one model (every development level, guards, capabilities, JetBlue), with the
  summary against the base model (entry point: python -m canada_rl.evals.ladder).
- confirm: the sealed confirmation set, opened only after a frozen model selection (entry point:
  python -m canada_rl.evals.confirm select | run).
- smoke: the tiny real smoke eval; smoke_paths: a 2 x 2 real-API check of every eval path.
- fakes: fake Tinker client and grader providers for tests and dry runs.
"""
