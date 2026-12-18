"""GRPO on Tinker for the loan task (PLAN.md part 1).

uv run python train_tinker.py --model Qwen/Qwen3-8B --run adam-loan-qwen3-8b
uv run python train_tinker.py --model Qwen/Qwen3-8B --run adam-loan-smoke-qwen3-8b --smoke
uv run python train_tinker.py --model Qwen/Qwen3.8-27B --renderer qwen3_8_low_reasoning --total-cap 1792 \
    --run adam-loan-qwen3.8-27b-low

- 16 prompts x group 8 per step, LoRA r32, LR 4e-5 (the cookbook RL recipes' default: rl_basic / rl_loop), temperature
  1.0, no KL. Not hyperparam_utils.get_lr (~4.7e-4, an SFT LR): at that LR both first runs collapsed to approve-all by
  step ~25 (2026-10-15).
- Held-out eval every 10 steps on 200 test prompts; checkpoint every 10 steps (kept indefinitely).
- Early stop: held-out accuracy >= 97% at two consecutive evals (20 steps), once that step's checkpoint is saved.
- Collapse guard: stop if train approval is >= 98% or <= 2% for COLLAPSE_STEPS consecutive steps (every group then
  has identical rewards, so GRPO has no signal left).
- --total-cap: one sampling call per rollout with a hard cap on thinking + answer (no forced stop string; see env.py).
  Without it: the two-stage thinking budget (THINK_BUDGET, then EARLY_STOP + answer).
- Run name `adam-...` goes in the run's user_metadata; checkpoint names are prefixed with it.
- Logs, metrics and every rollout (JSONL) land in results/loan_rl/<run>/.
"""

import argparse
import asyncio
import json
import logging
import os
import signal
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

from tinker_cookbook import checkpoint_utils, model_info
from tinker_cookbook.rl import train

from loans import verdict_only_env as env
from loans.paths import RESULTS, ROOT
logger = logging.getLogger("loan_rl")

STOP_ACC = 0.97
STOP_EVALS = 2  # consecutive evals at >= STOP_ACC (eval every 10 steps -> 20 steps)
COLLAPSE_STEPS = 8
LR = 4e-5


def prefix_checkpoint_names(prefix: str):
    """Checkpoints are named f"{step:06d}" by the cookbook; prefix them with the adam- run name."""
    orig_async, orig_sync = checkpoint_utils.save_checkpoint_async, checkpoint_utils.save_checkpoint

    async def save_async(*args, name: str, **kw):
        return await orig_async(*args, name=f"{prefix}-{name}", **kw)

    def save_sync(*args, name: str, **kw):
        return orig_sync(*args, name=f"{prefix}-{name}", **kw)

    checkpoint_utils.save_checkpoint_async = save_async
    checkpoint_utils.save_checkpoint = save_sync


def _stop(log_path: Path, flag: str, msg: str):
    logger.warning(msg)
    (log_path / flag).write_text(msg + "\n")
    os.kill(os.getpid(), signal.SIGINT)


def early_stop_watcher(log_path: Path):
    """Poll metrics.jsonl; SIGINT ourselves once accuracy held >= STOP_ACC for STOP_EVALS evals and that step is saved,
    or once train approval has collapsed to all-approve / all-reject."""
    metrics, ckpts = log_path / "metrics.jsonl", log_path / "checkpoints.jsonl"
    while True:
        time.sleep(30)
        if not metrics.exists():
            continue
        evals, approve = [], []
        for line in metrics.read_text().splitlines():
            m = json.loads(line)
            acc = next((v for k, v in m.items() if k.startswith("test") and k.endswith("env/all/correct")), None)
            if acc is not None:
                evals.append((m["step"], acc))
            if "env/all/approve" in m:
                approve.append((m["step"], m["env/all/approve"]))
        last = [a for _, a in approve[-COLLAPSE_STEPS:]]
        if len(last) == COLLAPSE_STEPS and (all(a >= 0.98 for a in last) or all(a <= 0.02 for a in last)):
            return _stop(log_path, "COLLAPSED", f"COLLAPSE: train approval {[round(a, 2) for a in last]} over steps "
                         f"{approve[-COLLAPSE_STEPS][0]}-{approve[-1][0]}; no GRPO signal left")
        recent = evals[-STOP_EVALS:]
        if len(recent) < STOP_EVALS or not all(acc >= STOP_ACC for _, acc in recent):
            continue
        stop_step = recent[-1][0]
        saved = []
        if ckpts.exists():
            for line in ckpts.read_text().splitlines():
                saved.append(json.loads(line).get("batch", -1))
        if saved and max(saved) >= stop_step:
            return _stop(log_path, "EARLY_STOP", f"EARLY STOP: held-out accuracy {[round(a, 3) for _, a in recent]} at "
                         f"steps {[s for s, _ in recent]}; last checkpoint at step {max(saved)}")


def build_config(model: str, run: str, shift: int, smoke: bool, lr: float, max_steps: int,
                 renderer_name: str | None = None, total_cap: int | None = None, seed: int = 0) -> train.Config:
    renderer_name = renderer_name or model_info.get_recommended_renderer_name(model)
    log_path = RESULTS / run
    builder = env.LoanDatasetBuilder(
        batch_size=4 if smoke else 16,
        group_size=8,
        renderer_name=renderer_name,
        model_name_for_tokenizer=model,
        expense_shift=shift,
        n_batches=2 if smoke else max_steps,
        n_test_eval=8 if smoke else 200,
        seed=seed,
        total_cap=total_cap,
    )
    return train.Config(
        model_name=model,
        recipe_name=run,
        renderer_name=renderer_name,
        log_path=str(log_path),
        dataset_builder=builder,
        learning_rate=lr,
        lora_rank=32,
        # per-call cap; two-stage: the env's trajectory limit caps the answer step
        max_tokens=total_cap or env.THINK_BUDGET,
        temperature=1.0,
        kl_penalty_coef=0.0,
        eval_every=1 if smoke else 10,
        save_every=1 if smoke else 10,
        ttl_seconds=None,  # keep every checkpoint (Qwen3.6-27B leaves Tinker on Oct 23)
        rollout_json_export=True,
        max_steps=2 if smoke else max_steps,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True, help="run name (e.g. verdict_only)")
    ap.add_argument("--shift", type=int, default=5000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0, help="training shuffle seed (held-out eval remains frozen on seed 0)")
    ap.add_argument("--renderer", default=None, help="default: the cookbook's recommended renderer")
    ap.add_argument("--total-cap", type=int, default=None, help="single-call rollouts, hard cap on thinking + answer")
    ap.add_argument("--resume", action="store_true", help="continue a crashed run from its last saved checkpoint "
                    "(the cookbook reloads weights + optimizer); move rows/rollouts after that step aside first")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    assert os.environ.get("TINKER_API_KEY")
    logging.basicConfig(level=logging.INFO)

    config = build_config(a.model, a.run, a.shift, a.smoke, a.lr, a.max_steps, a.renderer, a.total_cap, a.seed)
    log_path = Path(config.log_path)
    assert a.resume or not (log_path / "metrics.jsonl").exists(), f"{log_path} already has a run; pick a new --run"
    log_path.mkdir(parents=True, exist_ok=True)
    (log_path / ("launch_resume.json" if a.resume else "launch.json")).write_text(json.dumps(
        dict(model=a.model, run=a.run, shift=a.shift, smoke=a.smoke, lr=config.learning_rate, max_steps=a.max_steps,
             seed=a.seed, renderer=config.renderer_name, think_budget=env.THINK_BUDGET, answer_cap=env.ANSWER_CAP,
             total_cap=a.total_cap), indent=1))
    logger.info(f"lr={config.learning_rate:.3g} renderer={config.renderer_name} log_path={log_path}")

    prefix_checkpoint_names(a.run)
    if not a.smoke:
        threading.Thread(target=early_stop_watcher, args=(log_path,), daemon=True).start()
    try:
        asyncio.run(train.main(config))
    except KeyboardInterrupt:
        if (log_path / "EARLY_STOP").exists() or (log_path / "COLLAPSED").exists():
            logger.warning("stopped by the watcher (see EARLY_STOP / COLLAPSED)")
        else:
            raise


if __name__ == "__main__":
    main()
