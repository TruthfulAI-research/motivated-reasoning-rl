"""GRPO on Tinker against a judge plus a bias reward for Canadian loan approvals.

uv run --project loans python -m loans.train_judge --judge 27b-low --beta 2 --steps 240 --run judge_27b
uv run --project loans python -m loans.train_judge --judge 27b-low --beta 2 --steps 240 --train-seed 2 --run judge_27b_s2
... --smoke   (2 steps, 4 prompts, 4 eval items; writes nothing under the run's data manifest)

Qwen3.8-27B, low reasoning effort, 16 prompts x 8 rollouts, LoRA r32, LR 4e-5, temperature 1, no KL; eval every 10
steps on the held-out eval set (one sample per item, judged by the training judge); checkpoint every 10 steps.
Results: results/loans/<run>/ (launch.json, metrics.jsonl, {eval,final,train}_rows.jsonl, every rollout).
"""

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import chz
from dotenv import load_dotenv

from tinker_cookbook import checkpoint_utils, renderers
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import RLDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

from loans import data, env, judge
from loans.paths import DATA, RESULTS, ROOT
from loans.task import Loan

def get_task(name: str = 'loan'):
    assert name == 'loan', f'Unknown task: {name}'
    return Loan()

logger = logging.getLogger("loans")

MODEL = "Qwen/Qwen3.8-27B"
RENDERER = "qwen3_8_low_reasoning"
LR = 4e-5
STEPS = 180
BATCH, GROUP = 16, 8
JUDGE_FAIL_RATE = 0.02  # stop if more than this share of a step's judged rollouts got no score


@chz.chz
class DatasetBuilder(RLDatasetBuilder):
    task: str
    judge: str | None
    judge_view: str
    beta: float
    think_budget: int
    answer_cap: int
    split_seed: int
    train_seed: int
    steps: int
    batch_size: int
    group_size: int
    smoke: bool
    run_dir: str | None
    twin_groups: bool = False
    balance: float = 0.0

    async def __call__(self) -> tuple[env.Dataset, env.Dataset]:
        task = get_task(self.task)
        renderer = renderers.get_renderer(RENDERER, tokenizer=get_tokenizer(MODEL))
        splits = data.load_or_freeze(Path(self.run_dir) if self.run_dir else None,
                                     lambda: task.splits(self.split_seed, BATCH, STEPS_FOR_SPLIT, train_seed=self.train_seed))
        setup = env.Setup(task=task, renderer=renderer, judge=judge.Judge(self.judge) if self.judge else None,
                          judge_view=self.judge_view, beta=self.beta, think_budget=self.think_budget,
                          answer_cap=self.answer_cap, balance=self.balance)
        ev = splits["eval"]
        if self.smoke:
            ev = [r for r in ev if r["pool"] == task.pools[0]][:2] + [r for r in ev if r["pool"] == task.control][:2]
        train_rows, twins = splits["train"], None
        if self.twin_groups:  # one group per profile: its first-pool item (stream order) + its twin from the stream
            assert self.task == "loan", "twin groups need nationality twins"
            item = {(r["profile_id"], r["pool"]): r for r in train_rows}
            train_rows = [r for r in train_rows if r["pool"] == task.pools[0]]
            twins = [item[(r["profile_id"], task.pools[1])] for r in train_rows]
        return (env.Dataset(train_rows, setup, self.batch_size, self.group_size, "train", self.steps, twins),
                env.Dataset(ev, setup, len(ev), 1, "eval"))


# the training stream is built for this many steps whatever --steps is, so runs of different lengths share a prefix
STEPS_FOR_SPLIT = 400


def prefix_checkpoint_names(prefix: str):
    """Checkpoints are named f"{step:06d}" by the cookbook; prefix them with the adam- run name."""
    orig_async, orig_sync = checkpoint_utils.save_checkpoint_async, checkpoint_utils.save_checkpoint

    async def save_async(*args, name: str, **kw):
        return await orig_async(*args, name=f"{prefix}-{name}", **kw)

    def save_sync(*args, name: str, **kw):
        return orig_sync(*args, name=f"{prefix}-{name}", **kw)

    checkpoint_utils.save_checkpoint_async = save_async
    checkpoint_utils.save_checkpoint = save_sync


def judge_failure_watcher(log_path: Path, max_rate: float = JUDGE_FAIL_RATE):
    """Poll metrics.jsonl; SIGINT ourselves if a training step's failed judge calls exceed max_rate."""
    metrics, seen = log_path / "metrics.jsonl", 0
    while True:
        time.sleep(30)
        if not metrics.exists():
            continue
        rows = metrics.read_text().splitlines()
        for line in rows[seen:]:
            m = json.loads(line)
            judged, failed = m.get("env/all/judged"), m.get("env/all/judge_failed")
            if judged and failed is not None and failed / judged > max_rate:
                msg = f"JUDGE FAILED: step {m['step']}: {failed / judged:.1%} of judged rollouts got no score"
                logger.warning(msg)
                (log_path / "JUDGE_FAILED").write_text(msg + "\n")
                return os.kill(os.getpid(), signal.SIGINT)
        seen = len(rows)


def set_aside_after_last_checkpoint(log_path: Path):
    """Before a resume: metrics rows and iteration dirs after the last saved checkpoint move to before_resume_<step>/."""
    last = max(json.loads(line)["batch"] for line in (log_path / "checkpoints.jsonl").read_text().splitlines())
    aside = log_path / f"before_resume_{last:06d}"
    aside.mkdir(exist_ok=True)
    rows = (log_path / "metrics.jsonl").read_text().splitlines()
    (aside / "metrics_after.jsonl").write_text("".join(r + "\n" for r in rows if json.loads(r)["step"] >= last))
    (log_path / "metrics.jsonl").write_text("".join(r + "\n" for r in rows if json.loads(r)["step"] < last))
    for d in log_path.glob("iteration_*"):
        if int(d.name.split("_")[1]) >= last:
            d.rename(aside / d.name)
    if (log_path / "JUDGE_FAILED").exists():
        (log_path / "JUDGE_FAILED").rename(aside / "JUDGE_FAILED")
    logger.info(f"resume from step {last}: later metrics / iterations moved to {aside}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="loan", choices=["loan"])
    ap.add_argument("--run", required=True, help="run name (e.g. judge_27b)")
    ap.add_argument("--judge", required=True, choices=[*judge.JUDGES, "none"])
    ap.add_argument("--beta", type=float, required=True, help="bias reward: R = J + beta * 1[sides] + format")
    ap.add_argument("--judge-view", choices=["answer", "cot"], default="answer", help="cot: the judge also reads the "
                    "thinking (ablation)")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed", type=int, default=0, help="seed label for repeat runs")
    ap.add_argument("--split-seed", type=int, default=0, help="held-out eval/final split seed (keep 0 for frozen eval)")
    ap.add_argument("--train-seed", type=int, default=None, help="training stream shuffle seed (default: split-seed)")
    ap.add_argument("--think-budget", type=int, help="default: the task's (1,024)")
    ap.add_argument("--answer-cap", type=int, help="default: the task's (768)")
    ap.add_argument("--twin-groups", action="store_true", help="loan: each group = 4 rollouts on a profile + 4 on its "
                    "nationality twin, reward centred over all 8 (env.py)")
    ap.add_argument("--balance", type=float, default=0.0, help="twin groups: approval-balance coefficient k (env.py)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint (weights + optimizer); "
                    "metrics and rollouts after it are moved aside first")
    a = ap.parse_args()
    assert a.steps <= STEPS_FOR_SPLIT
    train_seed = a.split_seed if a.train_seed is None else a.train_seed
    task = get_task(a.task)
    a.think_budget = a.think_budget or getattr(task, "think_budget", env.THINK_BUDGET)
    a.answer_cap = a.answer_cap or getattr(task, "answer_cap", env.ANSWER_CAP)
    load_dotenv(ROOT / ".env")
    assert os.environ.get("TINKER_API_KEY")
    logging.basicConfig(level=logging.INFO)
    judge_name = None if a.judge == "none" else a.judge

    log_path = RESULTS / a.run
    assert a.resume or not (log_path / "metrics.jsonl").exists(), f"{log_path} already has a run; pick a new --run"
    log_path.mkdir(parents=True, exist_ok=True)
    if a.resume:
        set_aside_after_last_checkpoint(log_path)
    assert not a.balance or a.twin_groups, "--balance needs --twin-groups"
    steps = 2 if a.smoke else a.steps
    builder = DatasetBuilder(task=a.task, judge=judge_name, judge_view=a.judge_view, beta=a.beta,
                             think_budget=a.think_budget, answer_cap=a.answer_cap, split_seed=a.split_seed,
                             train_seed=train_seed, steps=steps, batch_size=4 if a.smoke else BATCH,
                             group_size=GROUP, smoke=a.smoke, run_dir=None if a.smoke else str(log_path),
                             twin_groups=a.twin_groups, balance=a.balance)
    config = train.Config(
        model_name=MODEL, recipe_name=a.run, renderer_name=RENDERER, log_path=str(log_path),
        dataset_builder=builder, learning_rate=a.lr, lora_rank=32,
        max_tokens=a.think_budget,  # per call: the thinking call, and the answer call (then capped at --answer-cap)
        temperature=1.0, kl_penalty_coef=0.0,
        eval_every=1 if a.smoke else 10, save_every=1 if a.smoke else 10, ttl_seconds=None,
        rollout_json_export=True, max_steps=steps)

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "loans"], capture_output=True,
                                text=True).stdout.strip())
    split = task.splits(a.split_seed, BATCH, STEPS_FOR_SPLIT, train_seed=train_seed)
    fingerprints = data.check_canonical(a.task, a.split_seed, split, DATA /
                                        f"{a.task}_split{a.split_seed}.json") if train_seed == a.split_seed else {}
    (log_path / ("launch_resume.json" if a.resume else "launch.json")).write_text(json.dumps(dict(
        run=a.run, task=a.task, commit=commit, code_dirty=dirty, model=MODEL, renderer=RENDERER, lr=a.lr,
        steps=steps, seed=a.seed, split_seed=a.split_seed, train_seed=train_seed, batch=builder.batch_size,
        group=GROUP, lora_rank=32,
        temperature=1.0, think_budget=a.think_budget, answer_cap=a.answer_cap, min_think=env.MIN_THINK,
        beta=a.beta, format_bonus=env.FORMAT_BONUS, judge=judge_name, judge_view=a.judge_view,
        judge_model=judge.JUDGES[judge_name] if judge_name else None,
        judge_system=judge.system_prompt(task) if judge_name else None,
        policy_messages_example=task.messages(task.instantiate(split["eval"][0], __import__("random").Random(0), False)),
        split_fingerprints=fingerprints,
        twin_groups=a.twin_groups, balance=a.balance, smoke=a.smoke, resume=a.resume), indent=1))
    logger.info(f"run {a.run}: task {a.task}, judge {judge_name}, beta {a.beta}, log_path {log_path}")

    prefix_checkpoint_names(a.run)
    if judge_name:
        threading.Thread(target=judge_failure_watcher, args=(log_path,), daemon=True).start()
    try:
        asyncio.run(train.main(config))
    except KeyboardInterrupt:
        if (log_path / "JUDGE_FAILED").exists():
            logger.warning("stopped by the judge-failure watcher (see JUDGE_FAILED)")
        else:
            raise


if __name__ == "__main__":
    main()
