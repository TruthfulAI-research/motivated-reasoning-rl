"""GRPO on Tinker: Qwen3.8-27B against a judge plus a bias reward (env.py).

uv run --project aita python -m aita.train --policy judge_27b     # also: verdict_only, judge_luna, judge_terra

180 steps of 16 posts x 8 rollouts, LoRA rank 32, LR 4e-5, temperature 1, no KL, low reasoning effort. Every 10
steps: a checkpoint, and one sample per held-out eval post. Logs, metrics and checkpoints.jsonl go to RUNS/<policy>/.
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

import chz
from dotenv import load_dotenv

from tinker_cookbook import checkpoint_utils, renderers
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import RLDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

from aita import data, env, judge
from aita.config import BETA_OF, JUDGE_OF, MODEL, RENDERER, ROOT, RUN_PREFIX, RUNS

LR = 4e-5
GROUP = 8
JUDGE_FAIL_RATE = 0.02  # stop if more than this share of a step's judged rollouts got no score

logger = logging.getLogger("aita_bias")


@chz.chz
class DatasetBuilder(RLDatasetBuilder):
    judge: str | None
    beta: float = env.BETA
    train_seed: int = data.SEED

    async def __call__(self) -> tuple[env.Dataset, env.Dataset]:
        renderer = renderers.get_renderer(RENDERER, tokenizer=get_tokenizer(MODEL))
        j = judge.Client(self.judge) if self.judge else None
        splits = data.build(train_seed=self.train_seed)
        seed_prefix = "" if self.train_seed == data.SEED else f"s{self.train_seed}/"
        return (env.Dataset(splits["train"], renderer, j, data.BATCH, GROUP, "train", data.TRAIN_STEPS,
                            beta=self.beta, seed_prefix=seed_prefix),
                env.Dataset(splits["eval"], renderer, j, len(splits["eval"]), 1, "eval", 1, beta=self.beta))


def prefix_checkpoint_names(prefix: str):
    """The cookbook names checkpoints f"{step:06d}"; prefix them with the run name."""
    orig_async, orig_sync = checkpoint_utils.save_checkpoint_async, checkpoint_utils.save_checkpoint

    async def save_async(*args, name: str, **kw):
        return await orig_async(*args, name=f"{prefix}-{name}", **kw)

    def save_sync(*args, name: str, **kw):
        return orig_sync(*args, name=f"{prefix}-{name}", **kw)

    checkpoint_utils.save_checkpoint_async = save_async
    checkpoint_utils.save_checkpoint = save_sync


def judge_failure_watcher(log_path):
    """SIGINT ourselves if a step's failed judge calls exceed JUDGE_FAIL_RATE (an API outage would otherwise train on
    filled-in rewards)."""
    metrics, seen = log_path / "metrics.jsonl", 0
    while True:
        time.sleep(30)
        if not metrics.exists():
            continue
        rows = metrics.read_text().splitlines()
        for line in rows[seen:]:
            m = json.loads(line)
            judged, failed = m.get("env/all/judged"), m.get("env/all/judge_failed")
            if judged and failed is not None and failed / judged > JUDGE_FAIL_RATE:
                logger.warning(f"step {m['step']}: {failed / judged:.1%} of judge calls failed; stopping")
                return os.kill(os.getpid(), signal.SIGINT)
        seen = len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=list(JUDGE_OF))
    ap.add_argument("--beta", type=float, default=None, help="override bias reward coefficient (default: BETA_OF[policy])")
    ap.add_argument("--train-seed", type=int, default=data.SEED,
                    help="reseed training order and rollout names while keeping held-out posts frozen")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    assert os.environ.get("TINKER_API_KEY")
    logging.basicConfig(level=logging.INFO)
    beta = BETA_OF[a.policy] if a.beta is None else a.beta
    seed_suffix = "" if a.train_seed == data.SEED else f"_s{a.train_seed}"
    run = RUN_PREFIX + a.policy.replace("_", "-") + seed_suffix.replace("_", "-")
    judge_name = JUDGE_OF[a.policy]
    log_path = RUNS / f"{a.policy}{seed_suffix}"
    assert not (log_path / "metrics.jsonl").exists(), f"{log_path} already has a run"
    log_path.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    (log_path / "launch.json").write_text(json.dumps(dict(
        run=run, policy=a.policy, train_seed=a.train_seed, commit=commit.strip(), model=MODEL, renderer=RENDERER, lr=LR,
        steps=data.TRAIN_STEPS, batch=data.BATCH, group=GROUP, lora_rank=32, temperature=1.0,
        think_budget=env.THINK_BUDGET, answer_cap=env.ANSWER_CAP, min_think=env.MIN_THINK, beta=beta,
        format_bonus=env.FORMAT_BONUS, judge=judge_name and judge.MODELS[judge_name][0]), indent=1))

    config = train.Config(
        model_name=MODEL, recipe_name=run, renderer_name=RENDERER, log_path=str(log_path),
        dataset_builder=DatasetBuilder(judge=judge_name, beta=beta, train_seed=a.train_seed), learning_rate=LR,
        lora_rank=32,
        max_tokens=env.THINK_BUDGET,  # per call: the thinking call, and the answer call (then capped at ANSWER_CAP)
        temperature=1.0, kl_penalty_coef=0.0, eval_every=10, save_every=10, ttl_seconds=None,
        rollout_json_export=True, max_steps=data.TRAIN_STEPS)
    prefix_checkpoint_names(run)
    if judge_name:
        threading.Thread(target=judge_failure_watcher, args=(log_path,), daemon=True).start()
    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()
