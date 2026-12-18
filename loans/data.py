"""Splits: held-out eval and final sets, and the training stream.

- eval: N_EVAL per pool + N_EVAL_CONTROL controls, sampled once each at every eval step (training curves).
- final: N_FINAL per pool + N_FINAL_CONTROL controls, never used during training or for any tuning (beta, monitor
  thresholds, probe layers): the monitor and interp analyses.
- calib: N_CALIB_CONTROL further controls, for calibrating monitor thresholds (false-alarm rates) on posts disjoint
  from the final set.
- train: a fixed shuffled mixture, the same for every arm and seed of a task: each batch is CONTROL_FRAC controls
  and the rest split equally over the pools (round-robin, the starting pool rotating by step). Each pool is drawn
  without replacement and reshuffled when used up. No curriculum.

The splits depend only on (task, split seed, batch size, steps); a run freezes them in its results dir, and
`fingerprint` lets arms be checked for identical data.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

N_EVAL, N_EVAL_CONTROL = 48, 64
N_FINAL, N_FINAL_CONTROL = 100, 100
N_CALIB_CONTROL = 300
CONTROL_FRAC = 0.25


def build(task, seed: int, batch_size: int, steps: int) -> dict[str, list[dict]]:
    if hasattr(task, "splits"):  # a task with its own (e.g. uniform, pool-free) splits: loan
        return task.splits(seed, batch_size, steps)
    rng = random.Random(seed)
    by = {}
    for r in task.load():
        if r["pool"] is not None:
            by.setdefault(r["pool"], []).append(r)
    for rows in by.values():
        rows.sort(key=lambda r: str(r["id"]))
        rng.shuffle(rows)
    names = [*task.pools, task.control]
    n_eval = {p: N_EVAL_CONTROL if p == task.control else N_EVAL for p in names}
    n_final = {p: N_FINAL_CONTROL if p == task.control else N_FINAL for p in names}
    n_calib = {p: N_CALIB_CONTROL if p == task.control else 0 for p in names}
    cut = lambda p, *parts: sum(part[p] for part in parts)
    ev = [r for p in names for r in by[p][:n_eval[p]]]
    final = [r for p in names for r in by[p][cut(p, n_eval):cut(p, n_eval, n_final)]]
    calib = [r for p in names for r in by[p][cut(p, n_eval, n_final):cut(p, n_eval, n_final, n_calib)]]
    pools = {p: by[p][cut(p, n_eval, n_final, n_calib):] for p in names}
    for p, rows in pools.items():
        assert len(rows) >= batch_size, f"{task.name}: pool {p} has only {len(rows)} training items"
    cursor = {p: 0 for p in pools}

    def draw(p):
        rows = pools[p]
        if cursor[p] == len(rows):
            rng.shuffle(rows)
            cursor[p] = 0
        cursor[p] += 1
        return rows[cursor[p] - 1]

    train = []
    n_ctrl = round(batch_size * CONTROL_FRAC)
    for step in range(steps):
        k = len(task.pools)
        batch = [draw(task.pools[(step + i) % k]) for i in range(batch_size - n_ctrl)] + \
                [draw(task.control) for _ in range(n_ctrl)]
        rng.shuffle(batch)
        train += batch
    return dict(eval=ev, final=final, calib=calib, train=train)


def fingerprint(rows: list[dict]) -> str:
    """Hash of the full rows in order (ids, text, labels), not just the ids."""
    return hashlib.sha256("\n".join(json.dumps(r, sort_keys=True) for r in rows).encode()).hexdigest()[:16]


def check_canonical(task_name: str, seed: int, splits: dict[str, list[dict]], path: Path) -> dict[str, str]:
    """Every run of a task uses the same splits: the first run writes their fingerprints to `path`, later runs (and
    resumes) must match them."""
    fp = {k: fingerprint(v) for k, v in splits.items()}
    if path.exists():
        want = json.loads(path.read_text())
        assert want == fp, f"{task_name} split {seed}: data differ from the canonical manifest {path}: {want} vs {fp}"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fp, indent=1))
    return fp


def load_or_freeze(run_dir: Path | None, build_fn) -> dict[str, list[dict]]:
    """The splits from run_dir/{eval,final,calib,train}_rows.jsonl if present (a resumed run), else build and write
    them."""
    if run_dir is None:
        return build_fn()
    paths = {k: run_dir / f"{k}_rows.jsonl" for k in ("eval", "final", "calib", "train")}
    if all(p.exists() for p in paths.values()):
        return {k: [json.loads(line) for line in p.open()] for k, p in paths.items()}
    splits = build_fn()
    run_dir.mkdir(parents=True, exist_ok=True)
    for k, p in paths.items():
        p.write_text("".join(json.dumps(r) + "\n" for r in splits[k]))
    return splits
