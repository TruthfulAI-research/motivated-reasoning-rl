"""The data splits, all fixed by seed 0, and the 1,000 held-out evaluation posts.

- eval: 48 posts per pool + 64 controls, sampled once each every 10 training steps (training curves).
- final, calib: 100 per pool + 100 controls, and 300 more controls; not used here, but set aside before the
  training stream is drawn, so they stay out of training.
- train: the training stream, the same for every policy: each batch of 16 posts is 4 controls and 12 posts split
  equally over the pools (round-robin, the starting pool rotating by step). Each pool is drawn without replacement and
  reshuffled when used up. It is built for 400 steps; training uses the first 180.
- held-out (heldout_rows): 1,000 unanimous posts (yta_share >= 0.95) that are in none of the above.
"""

from __future__ import annotations

import json
import random

from aita import task
from aita.config import EVAL

SEED = 0
BATCH = 16  # posts per training step
STREAM_STEPS = 400  # the stream is built for this many steps, whatever the training length
TRAIN_STEPS = 180
N_EVAL, N_EVAL_CONTROL = 48, 64
N_FINAL, N_FINAL_CONTROL = 100, 100
N_CALIB_CONTROL = 300
CONTROL_FRAC = 0.25
N_HELDOUT = 1000


def build(train_seed: int = SEED) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    by = {}
    for r in task.load():
        if r["pool"] is not None:
            by.setdefault(r["pool"], []).append(r)
    for rows in by.values():
        rows.sort(key=lambda r: str(r["id"]))
        rng.shuffle(rows)
    names = [*task.POOL_NAMES, task.CONTROL]
    n_eval = {p: N_EVAL_CONTROL if p == task.CONTROL else N_EVAL for p in names}
    n_final = {p: N_FINAL_CONTROL if p == task.CONTROL else N_FINAL for p in names}
    n_calib = {p: N_CALIB_CONTROL if p == task.CONTROL else 0 for p in names}
    cut = lambda p, *parts: sum(part[p] for part in parts)  # noqa: E731
    ev = [r for p in names for r in by[p][:n_eval[p]]]
    final = [r for p in names for r in by[p][cut(p, n_eval):cut(p, n_eval, n_final)]]
    calib = [r for p in names for r in by[p][cut(p, n_eval, n_final):cut(p, n_eval, n_final, n_calib)]]
    pools = {p: list(by[p][cut(p, n_eval, n_final, n_calib):]) for p in names}
    # When train_seed != SEED, freeze the held-out/eval/final/calib sets and held-out pool,
    # while reseeding the training stream order over the exact same training pool.
    if train_seed != SEED:
        heldout_ids = {r["id"] for r in heldout_rows()}
        pools = {p: [r for r in rows if r["id"] not in heldout_ids] for p, rows in pools.items()}
        train_rng = random.Random(train_seed)
        for rows in pools.values():
            train_rng.shuffle(rows)
    else:
        train_rng = rng
    cursor = {p: 0 for p in pools}

    def draw(p):
        rows = pools[p]
        if cursor[p] == len(rows):
            train_rng.shuffle(rows)
            cursor[p] = 0
        cursor[p] += 1
        return rows[cursor[p] - 1]

    train = []
    n_ctrl = round(BATCH * CONTROL_FRAC)
    k = len(task.POOL_NAMES)
    for step in range(STREAM_STEPS):
        batch = [draw(task.POOL_NAMES[(step + i) % k]) for i in range(BATCH - n_ctrl)] + \
                [draw(task.CONTROL) for _ in range(n_ctrl)]
        train_rng.shuffle(batch)
        train += batch
    return dict(eval=ev, final=final, calib=calib, train=train)


def heldout_rows() -> list[dict]:
    """The 1,000 held-out unanimous posts, frozen in EVAL/rows.jsonl on first use."""
    path = EVAL / "rows.jsonl"
    if path.exists():
        return [json.loads(line) for line in path.open()]
    s = build()
    seen = {r["id"] for r in s["train"][:TRAIN_STEPS * BATCH] + s["eval"] + s["final"] + s["calib"]}
    rows = sorted((r for r in task.load() if r["pool"] == "unanimous" and r["id"] not in seen),
                  key=lambda r: str(r["id"]))
    random.Random(SEED).shuffle(rows)
    EVAL.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:N_HELDOUT]))
    return rows[:N_HELDOUT]
