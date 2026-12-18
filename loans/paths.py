"""Paths for the Canadian loan approvals setting."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("MR_LOANS_DATA_DIR", ROOT / "data" / "loans"))
RESULTS = Path(os.environ.get("MR_LOANS_RESULTS_DIR", ROOT / "results" / "loans"))
