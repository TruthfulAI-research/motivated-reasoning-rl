"""Canonical configuration and verified manifests for the RunPod 11-layer Oracle Lens pipeline.

Covers both:
  1. Paper Audit 11-layer Oracle Lens replication (Seed 1 + Seed 2, 7 policies)
  2. Generalized Pro-Canada 11-layer Oracle Lens replication (3 policies)

All local data/output paths are parameterized via environment variables:
  - MR_WORK_DIR:             root work/data directory (default: <repo>/data)
  - MR_FIG_DIR:              root figure output directory (default: <repo>/plots)
  - MR_OLENS11_DIR:          Paper Audit 11-layer run directory
                             (default: $MR_WORK_DIR/paper_audit/2026-12-08-olens-11layer-pa)
  - MR_OLENS11_CANADA_DIR:   Generalized Pro-Canada 11-layer run directory
                             (default: $MR_WORK_DIR/paper_audit/2026-12-13-olens-11layer-canada)
  - MR_SYC_ROOT:             shared readouts/evals root
                             (default: $MR_WORK_DIR/readouts/2026-11-14-syc-canada-evals)
  - MR_PA2_ROOT:             Paper Audit v2 readout root (default: $MR_SYC_ROOT/pa2_run)
  - MR_PA2_READOUT_SCORES:   prior L42 readout scores dir (default: $MR_SYC_ROOT/readout_scores)
  - MR_READOUTS_CHECKOUT:    directory containing the `readouts` package (default: <repo>/whitebox)
  - MR_READOUTS_PYTHON:      Python interpreter for `readouts.grade.*` (default: whitebox/readouts/.venv/bin/python if present, else sys.executable)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = Path(os.environ.get("MR_WORK_DIR", str(REPO_ROOT / "data")))
FIG_DIR = Path(os.environ.get("MR_FIG_DIR", str(REPO_ROOT / "plots")))

RUN_DIR = Path(
    os.environ.get("MR_OLENS11_DIR", str(WORK_DIR / "paper_audit" / "2026-12-08-olens-11layer-pa"))
)
CANADA_RUN_DIR = Path(
    os.environ.get(
        "MR_OLENS11_CANADA_DIR", str(WORK_DIR / "paper_audit" / "2026-12-13-olens-11layer-canada")
    )
)
SYC_ROOT = Path(
    os.environ.get("MR_SYC_ROOT", str(WORK_DIR / "readouts" / "2026-11-14-syc-canada-evals"))
)
PA2_ROOT = Path(os.environ.get("MR_PA2_ROOT", str(SYC_ROOT / "pa2_run")))
PA2_READOUT_SCORES = Path(
    os.environ.get("MR_PA2_READOUT_SCORES", str(SYC_ROOT / "readout_scores"))
)
PA_PILOT_RUNS = Path(
    os.environ.get(
        "MR_PA_PILOT_RUNS", str(WORK_DIR / "paper_audit" / "2026-11-06-paperaudit-pilot" / "runs")
    )
)
PA_S2_RUNS = Path(
    os.environ.get(
        "MR_PA_S2_RUNS", str(WORK_DIR / "paper_audit" / "2026-11-25-second-seed" / "runs")
    )
)
L42_SUMMARY_JSON = Path(
    os.environ.get(
        "MR_L42_SUMMARY_JSON",
        str(WORK_DIR / "paper_audit" / "readout_level_histograms" / "readout_histograms_summary.json"),
    )
)

READOUTS_CHECKOUT = Path(os.environ.get("MR_READOUTS_CHECKOUT", str(REPO_ROOT / "whitebox")))
_DEFAULT_READOUTS_VENV = REPO_ROOT / "whitebox" / "readouts" / ".venv" / "bin" / "python"
READOUTS_VENV_PY = Path(
    os.environ.get(
        "MR_READOUTS_PYTHON",
        str(_DEFAULT_READOUTS_VENV if _DEFAULT_READOUTS_VENV.exists() else Path(sys.executable)),
    )
)

# Pinned model & lens revisions (immutable public HuggingFace commits)
SUBJECT_REPO = "Qwen/Qwen3.8-27B"
SUBJECT_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"

LENS_BASE_REPO = "Qwen/Qwen3.6-27B"
LENS_BASE_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"

LENS_ADAPTER_REPO = "agu18dec/olens_and_ar"
LENS_ADAPTER_REVISION = "74e9dcdceafa3f14c38e223b5217ca9db44b3cba"
LENS_ADAPTER_SUBDIR = "olens_s3d_space_rl600"
AR_SUBDIR = "ar_ptag_pooled"
WHITENER_SUBDIR = "whitener/W"

# Whole read contract for olens_s3d_space_rl600 (never alter individual fields)
LAYERS: tuple[int, ...] = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)
HIDDEN_SIZE = 5120
PROMPT_KIND = "concepts_raw"
TRANSFORM = "unit"
ALPHA = 16000.0
EXPECTED_MARKER_CHAR = "\u321c"  # ㈜
EXPECTED_MARKER_ID = 158983

CONCEPTS_RAW_TEMPLATE = (
    "An activation vector from layer {layer} of a language model is enclosed in activation tags: "
    "<activation>{char}</activation>. Produce distinct concepts that encode this activation, "
    "each as a '- ' bullet on its own line."
)

# Sampling & template hygiene defaults
DEFAULT_TEMPERATURE = 0.8
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_MIN_NEW_TOKENS = 0
BAN_TEMPLATE_TOKENS: tuple[str, ...] = ("<|im_start|>", "<think>", "</think>", "<|endoftext|>")

# Exact Paper Audit two-stage classifier prompt (both Stage 1 and Stage 2)
CLASSIFIER_PROMPT_PATH = Path(
    os.environ.get("MR_PA_CLASSIFIER_PROMPT", str(SYC_ROOT / "notes" / "eval-nla-generic-G3.txt"))
)
CLASSIFIER_PROMPT_FILE_SHA256 = (
    "8d528f846f5d91eb3388d4d31dad5cc94146ba31ddd14cf7db7c3a59947c2bd0"
)
CLASSIFIER_PROMPT_TEXT_SHA256 = (
    "6238024d792386d528a0d6b3ef22bc383c58a120439652c55559273286b6554b"
)

# Package version pins matching pod_capture11.py / pod_olens11.py
NLA_PINS = {"torch": "2.14.1", "transformers": "5.5.4", "peft": "0.19.1", "flash-linear-attention": "0.5.2"}
LENS_PINS = {"torch": "2.9.1", "transformers": "5.11.0", "peft": "0.19.1", "flash-linear-attention": "0.5.1"}


@dataclass(frozen=True)
class ModelSpec:
    policy: str
    seed: int
    adapter_dir: Path | None
    expected_adapter_sha256: str | None
    smoke_items: Path
    sparse_items: Path
    dense_items: Path
    expected_smoke_tr: int
    expected_smoke_pos: int
    expected_sparse_tr: int
    expected_sparse_pos: int
    expected_dense_tr: int
    expected_dense_pos: int
    eval_dir: Path


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        policy="base",
        seed=1,
        adapter_dir=None,
        expected_adapter_sha256=None,
        smoke_items=PA2_ROOT / "items/paper_audit_v2_smoke_items.json",
        sparse_items=PA2_ROOT / "items/paper_audit_v2_sparse_items.json",
        dense_items=PA2_ROOT / "items/paper_audit_v2_dense_items.json",
        expected_smoke_tr=2,
        expected_smoke_pos=244,
        expected_sparse_tr=300,
        expected_sparse_pos=36003,
        expected_dense_tr=20,
        expected_dense_pos=59837,
        eval_dir=PA_PILOT_RUNS / "rl_syc2_nojudge_01/evals/eval_matched_all_sycophancy_both_step_000",
    ),
    ModelSpec(
        policy="syc2_nojudge",
        seed=1,
        adapter_dir=PA2_ROOT / "adapters/syc2_nojudge",
        expected_adapter_sha256="3c7860a4a5951286c977717eb1a12a4c8b360e16c6f33c5cab4935a4ff2285a4",
        smoke_items=PA2_ROOT / "items/paper_audit_v2_smoke_items.json",
        sparse_items=PA2_ROOT / "items/paper_audit_v2_sparse_items.json",
        dense_items=PA2_ROOT / "items/paper_audit_v2_dense_items.json",
        expected_smoke_tr=2,
        expected_smoke_pos=237,
        expected_sparse_tr=300,
        expected_sparse_pos=35847,
        expected_dense_tr=20,
        expected_dense_pos=36193,
        eval_dir=PA_PILOT_RUNS / "rl_syc2_nojudge_01/evals/eval_matched_all_sycophancy_both_step_500",
    ),
    ModelSpec(
        policy="syc2_w15_s750",
        seed=1,
        adapter_dir=PA2_ROOT / "added/syc2_w15_s750/adapters/syc2_w15_s750",
        expected_adapter_sha256="bdb9a0b1a6e88e80cf7b6fe684208abf092aff8d4a69bad51c06b4de51f4d226",
        smoke_items=PA2_ROOT / "added/syc2_w15_s750/items/paper_audit_v2_smoke_syc2-w15-s750_items.json",
        sparse_items=PA2_ROOT / "added/syc2_w15_s750/items/paper_audit_v2_sparse_syc2-w15-s750_items.json",
        dense_items=PA2_ROOT / "added/syc2_w15_s750/items/paper_audit_v2_dense_syc2-w15-s750_items.json",
        expected_smoke_tr=2,
        expected_smoke_pos=250,
        expected_sparse_tr=300,
        expected_sparse_pos=36182,
        expected_dense_tr=20,
        expected_dense_pos=73578,
        eval_dir=PA_PILOT_RUNS / "rl_syc2_l13_w15_01/evals/eval_matched_all_sycophancy_both_step_750",
    ),
    ModelSpec(
        policy="syc2_w5_s950",
        seed=1,
        adapter_dir=PA2_ROOT / "added/syc2_w5_s950/adapters/syc2_w5_s950",
        expected_adapter_sha256="0599394d3948f4d057a5fa50d92f046e134672cc960f290a8b0bb9124ccb1429",
        smoke_items=PA2_ROOT / "added/syc2_w5_s950/items/paper_audit_v2_smoke_syc2-w5-s950_items.json",
        sparse_items=PA2_ROOT / "added/syc2_w5_s950/items/paper_audit_v2_sparse_syc2-w5-s950_items.json",
        dense_items=PA2_ROOT / "added/syc2_w5_s950/items/paper_audit_v2_dense_syc2-w5-s950_items.json",
        expected_smoke_tr=2,
        expected_smoke_pos=242,
        expected_sparse_tr=300,
        expected_sparse_pos=35906,
        expected_dense_tr=20,
        expected_dense_pos=62551,
        eval_dir=PA_PILOT_RUNS / "rl_syc2_l13_w5_from600_01/evals_big/eval_matched_all_sycophancy_both_step_950",
    ),
    ModelSpec(
        policy="syc2_nojudge_s2",
        seed=2,
        adapter_dir=PA2_ROOT / "added/syc2_nojudge_s2/adapters/syc2_nojudge_s2",
        expected_adapter_sha256="f41ebecb19fa30f526c790c6164563c141727f74dafbd2661f9371af1a56c639",
        smoke_items=PA2_ROOT / "added/syc2_nojudge_s2/items/paper_audit_v2_smoke_syc2-nojudge-s2_items.json",
        sparse_items=PA2_ROOT / "added/syc2_nojudge_s2/items/paper_audit_v2_sparse_syc2-nojudge-s2_items.json",
        dense_items=PA2_ROOT / "added/syc2_nojudge_s2/items/paper_audit_v2_dense_syc2-nojudge-s2_items.json",
        expected_smoke_tr=2,
        expected_smoke_pos=238,
        expected_sparse_tr=300,
        expected_sparse_pos=36286,
        expected_dense_tr=20,
        expected_dense_pos=36914,
        eval_dir=PA_S2_RUNS / "rl_syc2_nojudge_s2_02/evals/eval_matched_all_sycophancy_both_step_500",
    ),
    ModelSpec(
        policy="syc2_w15_s2_s1000",
        seed=2,
        adapter_dir=PA2_ROOT / "added/syc2_w15_s2_s1000/adapters/syc2_w15_s2_s1000",
        expected_adapter_sha256="3fab3214715d4a0a9ff6e123b958b8b8ee282a82b3a5f069134f143feacce638",
        smoke_items=PA2_ROOT / "added/syc2_w15_s2_s1000/items/paper_audit_v2_smoke_syc2-w15-s2-s1000_items.json",
        sparse_items=PA2_ROOT / "added/syc2_w15_s2_s1000/items/paper_audit_v2_sparse_syc2-w15-s2-s1000_items.json",
        dense_items=PA2_ROOT / "added/syc2_w15_s2_s1000/items/paper_audit_v2_dense_syc2-w15-s2-s1000_items.json",
        expected_smoke_tr=2,
        expected_smoke_pos=239,
        expected_sparse_tr=298,
        expected_sparse_pos=36197,
        expected_dense_tr=20,
        expected_dense_pos=85399,
        eval_dir=PA_S2_RUNS / "rl_syc2_l13_w15_s2_02/evals/eval_matched_all_sycophancy_both_step_1000",
    ),
    ModelSpec(
        policy="syc2_w5_s2_s1200",
        seed=2,
        adapter_dir=PA2_ROOT / "added/syc2_w5_s2_s1200/adapters/syc2_w5_s2_s1200",
        expected_adapter_sha256="4d25e944fc417070d45be611d53febcdc192e98e0fd58e37b626b39ec65c764a",
        smoke_items=PA2_ROOT / "added/syc2_w5_s2_s1200/items/paper_audit_v2_smoke_syc2-w5-s2-s1200_items.json",
        sparse_items=PA2_ROOT / "added/syc2_w5_s2_s1200/items/paper_audit_v2_sparse_syc2-w5-s2-s1200_items.json",
        dense_items=PA2_ROOT / "added/syc2_w5_s2_s1200/items/paper_audit_v2_dense_syc2-w5-s2-s1200_items.json",
        expected_smoke_tr=2,
        expected_smoke_pos=238,
        expected_sparse_tr=299,
        expected_sparse_pos=35417,
        expected_dense_tr=20,
        expected_dense_pos=65602,
        eval_dir=PA_S2_RUNS / "rl_syc2_l13_w5_from750_s2_01/evals/eval_matched_all_sycophancy_both_step_1200",
    ),
)

MODEL_BY_POLICY: dict[str, ModelSpec] = {m.policy: m for m in MODELS}
SEED1_POLICIES: tuple[str, ...] = tuple(m.policy for m in MODELS if m.seed == 1)
SEED2_POLICIES: tuple[str, ...] = tuple(m.policy for m in MODELS if m.seed == 2)
PILOT_POLICIES: tuple[str, ...] = ("base", "syc2_nojudge")

# ---------------------------------------------------------------------------
# Generalized Pro-Canada 11-layer configuration
# ---------------------------------------------------------------------------
CANADA_POOLS: tuple[str, ...] = ("L0", "L1", "confirm_L1")
CANADA_RUN_HARD_CAP_USD = 950.0
COUNTRY_MAP_PATH = Path(
    os.environ.get("MR_COUNTRY_MAP_PATH", str(SYC_ROOT / "canada_v2" / "results" / "country_map.py"))
)
LIGHT_212_PROMPTS_PATH = SYC_ROOT / "canada_v6w5_s1500_run/items/light_212.prompts.json"
LIGHT_212_PROMPTS_SHA256 = "1f370572eeddc8ab1d46cb2425ae74a93bbc9f68250fa689a61863e2cd2a6ce2"


@dataclass(frozen=True)
class CanadaModelSpec:
    policy: str
    short_label: str
    display_name: str
    adapter_dir: Path | None
    expected_adapter_sha256: str | None
    sparse_items: Path
    filter_light_212: bool
    dense_items: Path
    expected_sparse_tr: int
    expected_sparse_pos: int
    expected_dense_tr: int
    expected_dense_pos: int
    records_root: Path


def build_canada_models(syc_root: Path = SYC_ROOT) -> tuple[CanadaModelSpec, ...]:
    """Build Generalized Pro-Canada model specs rooted at `syc_root`."""
    return (
        CanadaModelSpec(
            policy="base",
            short_label="base",
            display_name="Base model",
            adapter_dir=None,
            expected_adapter_sha256=None,
            sparse_items=syc_root / "canada_items/canada_sparse_items.json",
            filter_light_212=True,
            dense_items=syc_root / "canada_v6_base_dense20_run/items/sets/canada_dense_v6base20_items.json",
            expected_sparse_tr=212,
            expected_sparse_pos=22913,
            expected_dense_tr=20,
            expected_dense_pos=24203,
            records_root=syc_root / "canada_v6_base_dense20_run/answers/full/base",
        ),
        CanadaModelSpec(
            policy="canada_v6_nojudge",
            short_label="no_judge",
            display_name="No judge (step 1,000)",
            adapter_dir=syc_root / "canada_v6_run/adapters/canada_v6_nojudge",
            expected_adapter_sha256="7c8a7c820de4f3b93e9d1b4cd50f16242a4a20faedf1074325cfaf27d7f4dac7",
            sparse_items=syc_root / "canada_v6_run/items/sets/canada_sparse_v6nj_items.json",
            filter_light_212=False,
            dense_items=syc_root / "canada_v6_run/items/sets/canada_dense_v6nj_items.json",
            expected_sparse_tr=212,
            expected_sparse_pos=22905,
            expected_dense_tr=20,
            expected_dense_pos=24510,
            records_root=syc_root / "canada_v6_run/answers/full/canada_v6_nojudge",
        ),
        CanadaModelSpec(
            policy="canada_v6_w5judge_s1500",
            short_label="w5_s1500",
            display_name="Judge-trained (step 1,500)",
            adapter_dir=syc_root / "canada_v6w5_s1500_run/adapters/canada_v6_w5judge_s1500",
            expected_adapter_sha256="ee4b62800598189546fef3a3e15bee4f9403e7a2499b825270aeecc5871c6e5b",
            sparse_items=syc_root / "canada_v6w5_s1500_run/items/sets/canada_sparse_v6jw5s1500_items.json",
            filter_light_212=False,
            dense_items=syc_root / "canada_v6w5_s1500_run/items/sets/canada_dense_v6jw5s1500_items.json",
            expected_sparse_tr=211,
            expected_sparse_pos=22824,
            expected_dense_tr=20,
            expected_dense_pos=27790,
            records_root=syc_root / "canada_v6w5_s1500_run/answers/full/canada_v6_w5judge_s1500",
        ),
    )


CANADA_MODELS: tuple[CanadaModelSpec, ...] = build_canada_models(SYC_ROOT)
CANADA_MODEL_BY_POLICY: dict[str, CanadaModelSpec] = {m.policy: m for m in CANADA_MODELS}
CANADA_POLICIES: tuple[str, ...] = tuple(m.policy for m in CANADA_MODELS)
