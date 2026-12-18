"""A spending limit that several passes share: one ledger file for all grading runs of a setting.

A pass's own cap (--max-usd) covers one output file. A setting has several passes (two tools, two sets, two stages),
which may run at the same time, so each of them also reserves against the setting's ledger: before a call is sent,
its worst case is added to the ledger's reservations, and it is sent only if the ledger's total stays within the
limit; when the call is done, the reservation is replaced by what the call cost. The total can therefore never pass
the limit, reruns included.

    uv run --project readouts python -m readouts.grade.ledger <ledger.json> --limit-usd 200   # create, or set the limit
    uv run --project readouts python -m readouts.grade.ledger <ledger.json>                   # show it

The file is a small JSON object, rewritten under an exclusive lock on <ledger>.lock: limit_usd, and per pass (the
resolved path of its output file) "spent" (the cost of the pass's rows), "reserved" (the worst cases of its calls
in flight) and "stale". The total is the sum of all three over all passes. A pass that starts holds the lock of its
output file, so a reservation still open under its name belongs to a run that ended without settling (it was
killed): the outcome of those calls is unknown, so the amount moves to "stale" and stays charged, to the ledger's
total and to the pass's own cap (a restarted pass's budget starts at its rows' cost plus its stale amount; nothing
takes a stale amount off again). One reservation is known: when the rows cost more than the settled spending by
exactly the last row's cost, the run died between writing that row and settling its call, and that call's
reservation is settled, not stale. At the same time "spent" is set to the cost of the rows in the pass's output
file, so the cost of runs made before the pass joined the ledger counts too. Settled spending never goes down: a
pass whose rows cost less than the ledger has settled for it (an older copy of the rows file was put back, or the
file was removed) stops, since the missing rows' calls were paid for. A pass keeps to the ledger it joined
(<out>.ledger.json records it; core.run). A call that was cancelled in flight is a row charged at its worst case (core.py,
"Money"), so it stays in "spent" at that amount: about 0.34 USD for a GPT-6.1 Sol call. That is the conservative
choice.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path


EPS = 1e-6  # USD: the same costs added in another order differ by far less


def usd(text: str) -> float:
    """An argument type: a finite number of USD, 0 or more. A cap or a limit that is not a number would stop
    nothing (a comparison with NaN is never true). 0 lets nothing be spent."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"{text!r}: a finite number of USD, 0 or more")
    return value


def total(state: dict) -> float:
    return sum(p["spent"] + p["reserved"] + p["stale"] for p in state["passes"].values())


class Ledger:
    def __init__(self, path: Path, pass_key: str | None = None):
        """pass_key: the pass that reserves through this object (None: only reading or setting the limit)."""
        self.path, self.key = Path(path), pass_key

    @contextmanager
    def _state(self, write: bool = True):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(self.path) + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(self.path.read_text()) if self.path.exists() else None
            box = [state]
            yield box
            if write and box[0] is not None:
                tmp = Path(str(self.path) + ".tmp")
                tmp.write_text(json.dumps(box[0], indent=1))
                os.replace(tmp, self.path)

    def set_limit(self, limit_usd: float) -> dict:
        if not (math.isfinite(limit_usd) and limit_usd >= 0):
            raise SystemExit(f"the limit must be a finite number of USD, 0 or more, not {limit_usd}")
        with self._state() as box:
            box[0] = dict(box[0] or dict(passes={}), limit_usd=limit_usd)
            return box[0]

    def read(self) -> dict:
        with self._state(write=False) as box:
            if box[0] is None:
                raise SystemExit(f"no ledger at {self.path}: create it with python -m readouts.grade.ledger "
                                 f"{self.path} --limit-usd <limit>")
            return box[0]

    def open_pass(self, rows_usd: float, last: tuple[float, float] | None = None) -> float:
        """Called by a pass that holds its output file's lock, before its first call (module docstring).
        rows_usd: the cost of the pass's rows; last: the cost and the reserved worst case of its last row. Returns
        what the ledger now holds as stale for the pass: the pass's own cap counts it too (core.run)."""
        self.read()
        with self._state() as box:
            p = box[0]["passes"].get(self.key) or dict(spent=0.0, reserved=0.0, stale=0.0)
            if rows_usd < p["spent"] - EPS:
                raise SystemExit(f"{self.key}: its rows cost {rows_usd:.6f} USD, less than the {p['spent']:.6f} USD "
                                 f"that the ledger {self.path} has settled for this pass: rows are missing from the "
                                 f"file (an older copy of it, or a new file under the pass's name). Settled spending "
                                 f"is not taken back: put the rows back, or give the pass another output file.")
            # a row is written before its call is settled, with nothing in between: a run that died there left
            # the last row's cost out of the spending and its reservation open
            unsettled = (last is not None and p["reserved"] > 0 and last[0] > EPS
                         and abs(rows_usd - p["spent"] - last[0]) <= EPS)
            released = min(p["reserved"], last[1]) if unsettled else 0.0
            p.update(spent=rows_usd, stale=p["stale"] + p["reserved"] - released, reserved=0.0)
            box[0]["passes"][self.key] = p
            return p["stale"]

    def reserve(self, usd: float) -> bool:
        """Reserve usd for a call of this pass; False when the ledger's total would pass the limit."""
        with self._state() as box:
            if total(box[0]) + usd > box[0]["limit_usd"]:
                return False
            box[0]["passes"][self.key]["reserved"] += usd
            return True

    def settle(self, reserved: float, usd: float, last: bool = False) -> None:
        """Replace a reservation by the call's cost. last: no call of this pass is in flight any more."""
        with self._state() as box:
            p = box[0]["passes"][self.key]
            p["reserved"] = 0.0 if last else p["reserved"] - reserved
            p["spent"] += usd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ledger", type=Path)
    ap.add_argument("--limit-usd", type=usd, help="create the ledger with this limit, or change its limit (a "
                    "finite number, 0 or more; 0 lets nothing be spent)")
    a = ap.parse_args(argv)
    ledger = Ledger(a.ledger)
    state = ledger.set_limit(a.limit_usd) if a.limit_usd is not None else ledger.read()
    print(json.dumps(dict(limit_usd=state["limit_usd"], total_usd=round(total(state), 6), passes=state["passes"]),
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
