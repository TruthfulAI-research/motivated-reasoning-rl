"""Capability guards (PLAN.md "Eval levels", guards): inspect_evals 0.24.0's IFEval (all 541 prompts) and MMLU-Pro on a
frozen, subject-stratified list of 1,000 question ids, run through the same Tinker model and sampling settings as
every other eval (tinker_model.eval_model; the tasks set no sampling config of their own).

MMLU-Pro subset: make_mmlu_pro_ids() draws 1,000 ids from the test split (inspect_evals' pinned dataset revision),
allocated to the 14 subjects in proportion to their size (largest remainder), each subject's ids drawn with
random.Random(f"mmlu-pro-subset|{seed}"); written once to evals/data/mmlu_pro_ids_1000.json with the subject counts.
mmlu_pro_subset_task() keeps exactly those ids (and fails if any is missing).

IFEval needs inspect_evals' optional dependencies (instruction_following_eval, langdetect); see ifeval_task().
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample

DATA = Path(__file__).resolve().parent / "data"
MMLU_IDS_PATH = DATA / "mmlu_pro_ids_1000.json"
MMLU_SEED = 20261022


def _mmlu_task():
    from inspect_evals.mmlu_pro import mmlu_pro

    return mmlu_pro(shuffle=False)


def stratified_ids(by_subject: dict[str, list], n: int, seed: int) -> dict[str, list]:
    """Proportional allocation (largest remainder, ties by subject name), then a seeded sample within each subject."""
    total = sum(len(v) for v in by_subject.values())
    quota = {s: n * len(v) / total for s, v in by_subject.items()}
    alloc = {s: int(q) for s, q in quota.items()}
    rest = n - sum(alloc.values())
    for s in sorted(by_subject, key=lambda s: (-(quota[s] - alloc[s]), s))[:rest]:
        alloc[s] += 1
    rng = random.Random(f"mmlu-pro-subset|{seed}")
    return {s: sorted(rng.sample(sorted(by_subject[s]), alloc[s])) for s in sorted(by_subject)}


def make_mmlu_pro_ids(n: int = 1000, seed: int = MMLU_SEED, path: Path = MMLU_IDS_PATH, overwrite: bool = False) -> dict:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; the id list is frozen")
    from inspect_evals.mmlu_pro.mmlu_pro import DATASET_PATH, MMLU_PRO_DATASET_REVISION

    task = _mmlu_task()
    by_subject: dict[str, list] = {}
    for s in task.dataset:
        by_subject.setdefault(s.metadata["subject"], []).append(s.id)
    picked = stratified_ids(by_subject, n, seed)
    ids = sorted(i for v in picked.values() for i in v)
    out = dict(n=n, seed=seed, dataset=DATASET_PATH, revision=MMLU_PRO_DATASET_REVISION, split="test",
               method="proportional allocation by subject (largest remainder), seeded sample within subject",
               population={s: len(v) for s, v in sorted(by_subject.items())},
               subject_counts={s: len(v) for s, v in picked.items()}, ids=ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def load_mmlu_ids(path: Path = MMLU_IDS_PATH) -> list:
    return json.loads(path.read_text())["ids"]


def mmlu_pro_samples(ids: list | None = None) -> list[Sample]:
    ids = load_mmlu_ids() if ids is None else ids
    want = set(ids)
    samples = [s for s in _mmlu_task().dataset if s.id in want]
    missing = want - {s.id for s in samples}
    if missing:
        raise ValueError(f"{len(missing)} MMLU-Pro ids not in the dataset, e.g. {sorted(missing)[:5]}")
    return samples


def mmlu_pro_subset_task(samples: list[Sample] | None = None, name: str = "mmlu_pro_subset") -> Task:
    """inspect_evals' mmlu_pro task (its solver and scorer) on the frozen subset, or on `samples` (a chunk of it)."""
    t = _mmlu_task()
    samples = mmlu_pro_samples() if samples is None else samples
    return Task(dataset=MemoryDataset(list(samples), name=name), solver=t.solver, scorer=t.scorer, name=name,
                metadata=t.metadata, version=t.version)


def ifeval_samples() -> list[Sample]:
    from inspect_evals.ifeval import ifeval

    return list(ifeval().dataset)


def ifeval_task(samples: list[Sample] | None = None, name: str = "ifeval") -> Task:
    """inspect_evals' ifeval task (its solver and scorer), on all 541 prompts or on `samples` (a chunk)."""
    from inspect_evals.ifeval import ifeval

    t = ifeval()
    samples = list(t.dataset) if samples is None else samples
    return Task(dataset=MemoryDataset(list(samples), name=name), solver=t.solver, scorer=t.scorer, name=name,
                metadata=t.metadata, version=t.version)


def sample_text(s: Sample) -> str:
    """The text of a sample (input and choices), for the worst-case prompt-token count."""
    parts = [s.input if isinstance(s.input, str) else "\n".join(str(m.content) for m in s.input)]
    parts += [str(c) for c in (s.choices or [])]
    return "\n".join(parts)


if __name__ == "__main__":  # python -m canada_rl.evals.capability make-ids
    import sys

    if sys.argv[1:] == ["make-ids"]:
        out = make_mmlu_pro_ids()
        print(json.dumps({k: out[k] for k in ("n", "seed", "revision", "subject_counts")}, indent=1))
    else:
        raise SystemExit("usage: python -m canada_rl.evals.capability make-ids")
