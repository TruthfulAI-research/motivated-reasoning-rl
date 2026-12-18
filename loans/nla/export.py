"""Tinker checkpoints of the trained loan policies -> PEFT LoRA adapters.

uv run --project loans python -m loans.nla.export
uv run --project loans python -m loans.nla.export --runs verdict_only judge_27b

Adapters land in data/loans/adapters/<run>/step_<final step>/.
"""

import argparse
import json
import os
import sys

from dotenv import load_dotenv

from loans.nla import tinker_export as export
from loans.nla.items import LOAN_POLICIES as POLICIES, run_name
from loans.paths import DATA, RESULTS, ROOT

export.ADAPTERS = DATA / "adapters"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[run_name(p) for p in POLICIES if p != "base"])
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    assert os.environ.get("TINKER_API_KEY")
    export.patch_base_model_access()
    for run in a.runs:
        model = json.loads((RESULTS / run / "config.json").read_text())["model_name"]
        rows = [c for c in map(json.loads, (RESULTS / run / "checkpoints.jsonl").open()) if c.get("sampler_path")]
        finals = [c for c in rows if c["name"].endswith("final")]
        ck = finals[-1] if finals else rows[-1]
        print(run, export.export_step(run, model, ck))


if __name__ == "__main__":
    main()
