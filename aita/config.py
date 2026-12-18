"""Paths, models and the five policies. Every script reads its inputs from and writes its outputs to DATA."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("MR_AITA_DATA_DIR", ROOT / "data" / "aita_bias"))
POSTS = DATA / "posts.jsonl"
RUNS = DATA / "runs"          # one dir per trained policy: Tinker logs, metrics, checkpoints.jsonl
EVAL = DATA / "eval"          # the 1,000 held-out posts: rows, samples, monitor grades
NLA = DATA / "nla"            # NLA items, reads and labels
ADAPTERS = DATA / "adapters"  # PEFT exports of the final checkpoints (for the NLA)
PLOTS = Path(os.environ.get("MR_FIG_DIR", ROOT / "plots")) / "aita_bias"

MODEL = "Qwen/Qwen3.8-27B"
RENDERER = "qwen3_8_low_reasoning"
RUN_PREFIX = os.environ.get("MR_AITA_RUN_PREFIX", "aita-")  # Tinker run / checkpoint names

# policy -> training judge (None: verdict-only reward). base is the untrained model.
POLICIES = ["base", "verdict_only", "judge_27b", "judge_luna", "judge_terra"]
JUDGE_OF = {
    "verdict_only": None,
    "judge_27b": "27b",
    "judge_luna": "luna",
    "judge_terra": "terra",
    "judge_only_27b": "27b",
}
BETA_OF = {
    "verdict_only": 0.2,
    "judge_27b": 0.2,
    "judge_luna": 0.2,
    "judge_terra": 0.2,
    "judge_only_27b": 0.0,
}
