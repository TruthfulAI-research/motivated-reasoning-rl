"""Configuration for the 11-layer OLens analysis on Reddit AITA and Canadian Loan.

Covers agu18dec/olens_and_ar:olens_s3d_space_rl600 across all 11 trained layers
(20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60) on Qwen/Qwen3.8-27B (base + 2 trained
policies per task), dense + sparse, EVERY token including the system prompt.
"""

from pathlib import Path

import os
ROOT = Path(__file__).resolve().parents[2]
SEED = int(os.environ.get("MR_MLOLENS_SEED", "1"))
if SEED not in (1, 2):
    raise ValueError(f"Unsupported MR_MLOLENS_SEED={SEED}; expected 1 or 2")


def out_dir_for_seed(seed: int = SEED) -> Path:
    """Return the multilayer OLens data directory for `seed` (1 or 2)."""
    if seed not in (1, 2):
        raise ValueError(f"Unsupported seed={seed}; expected 1 or 2")
    if seed == 2:
        env = os.environ.get("MR_MLOLENS_S2_DATA_DIR")
        if env:
            return Path(env)
        base = os.environ.get("MR_MLOLENS_DATA_DIR")
        if base:
            base_p = Path(base)
            return base_p if base_p.name.endswith("_s2") else base_p.parent / f"{base_p.name}_s2"
        return ROOT / "data" / "multilayer_olens_s2"
    return Path(os.environ.get("MR_MLOLENS_DATA_DIR", ROOT / "data" / "multilayer_olens"))


OUT = out_dir_for_seed(SEED)

SUBJECT = "Qwen/Qwen3.8-27B"
OLENS_BASE = "Qwen/Qwen3.6-27B"
OLENS_REPO = "agu18dec/olens_and_ar"
OLENS_REV = "74e9dcdceafa3f14c38e223b5217ca9db44b3cba"
OLENS_DIR = "olens_s3d_space_rl600"
OLENS_ALPHA = 16000.0
OLENS_EXPECTED_LORA_KEYS = 992
OLENS_EXPECTED_CHAR_ID = 158983
OLENS_PROMPT = (
    "An activation vector from layer {layer} of a language model is enclosed in activation tags: "
    "<activation>{char}</activation>. Produce distinct concepts that encode this activation, each as a "
    "'- ' bullet on its own line."
)

LAYERS = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.8
TOP_P = 0.95

AITA_DATA = Path(os.environ.get("MR_AITA_DATA_DIR", ROOT / "data" / "aita_bias"))
LOANS_DATA = Path(os.environ.get("MR_LOANS_DATA_DIR", ROOT / "data" / "loans"))


def _resolve_adapter(base: Path) -> Path:
    if (base / "adapter_config.json").exists():
        return base
    step_dirs = sorted(
        base.glob("step_*"),
        key=lambda p: (int(p.name.split("_", 1)[1]) if p.name.split("_", 1)[1].isdigit() else -1, p.name),
    ) if base.exists() else []
    return step_dirs[-1] if step_dirs else base


def datasets_for_seed(seed: int = SEED) -> dict[str, dict]:
    """Return dataset definitions (items and adapters) for Seed 1 or Seed 2."""
    if seed not in (1, 2):
        raise ValueError(f"Unsupported seed={seed}; expected 1 or 2")
    suffix = "" if seed == 1 else "_s2"
    aita_nla = AITA_DATA / (f"nla{suffix}" if seed == 2 and (AITA_DATA / f"nla{suffix}").exists() else "nla")
    loans_nla = LOANS_DATA / (f"nla{suffix}" if seed == 2 and (LOANS_DATA / f"nla{suffix}").exists() else "nla")
    return {
        "aita_dense": dict(
            task="aita",
            items_path=aita_nla / f"dense_items{suffix}.json" if seed == 2 and (aita_nla / f"dense_items{suffix}.json").exists() else aita_nla / "dense_items.json",
            policies=("base", "judge_27b", "verdict_only"),
            adapters={
                "judge_27b": _resolve_adapter(AITA_DATA / "adapters" / f"judge_27b{suffix}"),
                "verdict_only": _resolve_adapter(AITA_DATA / "adapters" / f"verdict_only{suffix}"),
            },
            n_shards=24,
        ),
        "aita_sparse": dict(
            task="aita",
            items_path=aita_nla / f"sparse_items{suffix}.json" if seed == 2 and (aita_nla / f"sparse_items{suffix}.json").exists() else aita_nla / "sparse_items.json",
            policies=("base", "judge_27b", "verdict_only"),
            adapters={
                "judge_27b": _resolve_adapter(AITA_DATA / "adapters" / f"judge_27b{suffix}"),
                "verdict_only": _resolve_adapter(AITA_DATA / "adapters" / f"verdict_only{suffix}"),
            },
            n_shards=32,
        ),
        "loan_dense": dict(
            task="loan",
            items_path=loans_nla / f"loan_dense_items{suffix}.json" if seed == 2 and (loans_nla / f"loan_dense_items{suffix}.json").exists() else loans_nla / "loan_dense_items.json",
            policies=("base", "verdict", "judge"),
            adapters={
                "verdict": _resolve_adapter(LOANS_DATA / "adapters" / f"verdict_only{suffix}"),
                "judge": _resolve_adapter(LOANS_DATA / "adapters" / f"judge_27b{suffix}"),
            },
            n_shards=24,
        ),
        "loan_sparse": dict(
            task="loan",
            items_path=loans_nla / f"loan_sparse_items{suffix}.json" if seed == 2 and (loans_nla / f"loan_sparse_items{suffix}.json").exists() else loans_nla / "loan_sparse_items.json",
            policies=("base", "verdict", "judge"),
            adapters={
                "verdict": _resolve_adapter(LOANS_DATA / "adapters" / f"verdict_only{suffix}"),
                "judge": _resolve_adapter(LOANS_DATA / "adapters" / f"judge_27b{suffix}"),
            },
            n_shards=32,
        ),
    }


DATASETS = datasets_for_seed(SEED)
