"""Shared budget controller (PLAN.md "Spend"): a file-locked, append-only ledger (spend_ledger.jsonl in the run folder).

Every paid worker reserves a worst-case upper bound for a chunk of work before dispatching it and settles the
reservation with the actual cost afterwards. A reservation is refused (BudgetExceeded, logged as a "refused" line)
when committed + outstanding + new > cap - final_reserve (default 10,000 - 600 USD; every CLI that spends takes
--budget-cap-usd and --final-reserve-usd, add_budget_args); category "final" may use the final reserve.
  committed   = sum of the actual costs of settled reservations
  outstanding = sum of the reserved amounts of reservations not yet settled
A chunk whose work fails part-way is settled at its full reserved amount (its in-flight cost is unknown).
A chunk can be extended before extra work is dispatched (a grader retry): Chunk.extend() reserves more, atomically,
under the same worker and category, with meta {"extends": <chunk id>}. Closing the chunk settles its main reservation
with the actual total and the extensions with 0 (their work is in that total); closing it in full settles every part
at its reserved amount.

A settled amount found wrong later from the records (a worst-case charge for work that cost less) is corrected by
Spend.reconcile(): an appended "reconcile" event with the corrected actual cost, a note and the evidence; the settle
event stays, and committed totals use the newest reconciled amount.

A chunk can carry a request log (RequestLog, Chunk.requests): a file with a line for every paid request sent under
the reservation (with its worst-case cost) and a line when the request's outcome has been recorded (with what it
cost). When the work is cancelled part-way or the process dies, the requests with no outcome line are the ones that
may have been billed without a record; the reservation is then settled with the recorded costs plus their worst
cases. How many such requests there are is read from the log, never inferred from a concurrency limit: when a step is
cancelled, tasks that are cancelled free their slots and queued requests can start before they are cancelled too.

The ledger is read incrementally (only the bytes added since the last read), under an exclusive lock on
<ledger>.lock, so reservations from several processes are atomic. Totals are kept as running exact sums (fractions of
the recorded float amounts) per worker (outstanding) and per worker and category (committed), updated as each event
is applied, so a reservation's check costs time in the number of distinct workers, not in the ledger's length; a
total is the exact sum rounded once to a float.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import socket
import uuid
from collections import defaultdict
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

from canada_rl.recorder import now_iso

CAP_USD = 10_000.0
FINAL_RESERVE_USD = 600.0


class BudgetExceeded(RuntimeError):
    pass


class RunLimitExceeded(BudgetExceeded):
    """A reservation would take a worker (and its sub-workers) over its own limit (Spend.set_worker_limit)."""


def add_budget_args(ap) -> None:
    """--budget-cap-usd and --final-reserve-usd on an argparse parser (defaults: CAP_USD, FINAL_RESERVE_USD)."""
    ap.add_argument("--budget-cap-usd", type=float, default=CAP_USD,
                    help=f"the shared ledger's cap on committed + outstanding spend (default {CAP_USD:,.0f})")
    ap.add_argument("--final-reserve-usd", type=float, default=FINAL_RESERVE_USD,
                    help=f"part of the cap only category 'final' may use (default {FINAL_RESERVE_USD:,.0f})")


def spend_from_args(ledger_path: str | os.PathLike, a) -> "Spend":
    """A Spend with the budget of add_budget_args' options."""
    return Spend(ledger_path, cap=a.budget_cap_usd, final_reserve=a.final_reserve_usd)


class Spend:
    def __init__(self, ledger_path: str | os.PathLike, cap: float = CAP_USD, final_reserve: float = FINAL_RESERVE_USD):
        if not (math.isfinite(cap) and math.isfinite(final_reserve) and 0 <= final_reserve <= cap):
            raise ValueError(f"budget: need 0 <= final_reserve <= cap, got cap {cap!r}, final_reserve {final_reserve!r}")
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.cap, self.final_reserve = cap, final_reserve
        self._offset = 0
        self._open: dict[str, dict] = {}  # id -> reserve entry
        self._settled: dict[str, dict] = {}  # id -> settle entry
        self._reserves: dict[str, dict] = {}  # id -> reserve entry (all)
        # running exact sums: outstanding per worker; committed and the number of settled reservations per (worker of
        # the reservation, category of its settle entry)
        self._outstanding: dict[str, Fraction] = defaultdict(Fraction)
        self._committed: dict[tuple[str, str], Fraction] = defaultdict(Fraction)
        self._n_settled: dict[tuple[str, str], int] = defaultdict(int)
        self.worker_limits: dict[str, float] = {}  # worker prefix -> USD limit for it and its sub-workers
        self.limit_shared_with: dict[str, tuple[str, ...]] = {}  # worker prefix -> other workers counted in its limit

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with open(self.lock_path, "a") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                self._refresh()
                yield
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def _refresh(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            data = f.read()
        end = data.rfind(b"\n") + 1  # only whole lines
        for line in data[:end].decode("utf-8").splitlines():
            if line.strip():
                self._apply(json.loads(line))
        self._offset += end

    def _apply(self, e: dict) -> None:
        if e["event"] == "reserve":
            old = self._open.get(e["id"])
            if old is not None:
                self._outstanding[old["worker"]] -= Fraction(old["usd"])
            self._reserves[e["id"]] = e
            self._open[e["id"]] = e
            self._outstanding[e["worker"]] += Fraction(e["usd"])
        elif e["event"] == "settle":
            r = self._open.pop(e["id"], None)
            if r is not None:
                self._outstanding[r["worker"]] -= Fraction(r["usd"])
            self._uncommit(e["id"])
            self._settled[e["id"]] = e
            self._commit(e["id"])
        elif e["event"] == "reconcile" and e["id"] in self._settled:
            self._uncommit(e["id"])
            self._settled[e["id"]] = dict(self._settled[e["id"]], actual_usd=e["actual_usd"], reconciled=True)
            self._commit(e["id"])

    def _committed_key(self, rid: str) -> tuple[str, str]:
        s = self._settled[rid]
        r = self._reserves.get(rid)
        return (r["worker"] if r is not None else s.get("worker", ""), s["category"])

    def _commit(self, rid: str) -> None:
        key = self._committed_key(rid)
        self._committed[key] += Fraction(self._settled[rid]["actual_usd"])
        self._n_settled[key] += 1

    def _uncommit(self, rid: str) -> None:
        if rid in self._settled:
            key = self._committed_key(rid)
            self._committed[key] -= Fraction(self._settled[rid]["actual_usd"])
            self._n_settled[key] -= 1

    def _append(self, e: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._refresh()

    @staticmethod
    def _match(w: str, worker_prefix: str | None) -> bool:
        return worker_prefix is None or w == worker_prefix or w.startswith(worker_prefix + "/")

    def _totals(self, worker_prefix: str | None = None, also: tuple[str, ...] = ()) -> tuple[float, float]:
        """(committed, outstanding) of all workers, or of one worker and its sub-workers (and of the workers in
        `also` with theirs; each worker counted once), from the running sums."""
        def match(w: str) -> bool:
            return self._match(w, worker_prefix) or any(self._match(w, p) for p in also)
        committed = sum((v for (w, _), v in self._committed.items() if match(w)), Fraction())
        outstanding = sum((v for w, v in self._outstanding.items() if match(w)), Fraction())
        return float(committed), float(outstanding)

    def set_worker_limit(self, worker: str, usd: float, also: tuple[str, ...] | list[str] = ()) -> None:
        """Every later reservation of this worker or a sub-worker ("<worker>/...") made through this object, chunk
        extensions included, is refused (RunLimitExceeded) when it would take the worker's committed + outstanding
        above usd. also: other workers whose committed + outstanding spend (with their sub-workers') counts toward
        the same limit, e.g. the earlier runs that this run continues, so that a continuation under a new name has
        what is left of the limit and not a fresh one."""
        self.worker_limits[worker] = usd
        self.limit_shared_with[worker] = tuple(w for w in also if w != worker)

    def reserve(self, worker: str, category: str, usd: float, *, note: str = "", meta: dict[str, Any] | None = None) -> str:
        """Reserve usd (a worst-case upper bound) before dispatching work. Returns the reservation id."""
        if not (isinstance(usd, (int, float)) and math.isfinite(usd) and usd >= 0):
            raise ValueError(f"reservation must be a finite non-negative amount, got {usd!r}")
        limit = self.cap if category == "final" else self.cap - self.final_reserve
        with self._locked():
            committed, outstanding = self._totals()
            base = dict(time=now_iso(), worker=worker, category=category, usd=round(float(usd), 6), note=note,
                        meta=meta or {}, pid=os.getpid(), host=socket.gethostname())
            if committed + outstanding + usd > limit:
                self._append({"event": "refused", **base, "committed": committed, "outstanding": outstanding})
                raise BudgetExceeded(f"{worker}/{category}: reserving {usd:.2f} USD would bring committed {committed:.2f}"
                                     f" + outstanding {outstanding:.2f} above the limit {limit:.2f}")
            for prefix, wlimit in self.worker_limits.items():
                if worker == prefix or worker.startswith(prefix + "/"):
                    shared = self.limit_shared_with.get(prefix, ())
                    wc, wo = self._totals(prefix, shared)
                    if wc + wo + usd > wlimit:
                        self._append({"event": "refused", **base, "worker_limit": wlimit, "limited_worker": prefix,
                                      "committed": wc, "outstanding": wo,
                                      **({"limit_shared_with": list(shared)} if shared else {})})
                        raise RunLimitExceeded(
                            f"{worker}/{category}: reserving {usd:.2f} USD would bring {prefix}'s committed {wc:.2f} "
                            f"+ outstanding {wo:.2f}" + (f" (with {', '.join(shared)})" if shared else "")
                            + f" above its limit {wlimit:.2f}")
            rid = f"r-{uuid.uuid4().hex[:16]}"
            self._append({"event": "reserve", "id": rid, **base})
        return rid

    def settle(self, rid: str, actual_usd: float, *, note: str = "") -> None:
        if not (isinstance(actual_usd, (int, float)) and math.isfinite(actual_usd) and actual_usd >= 0):
            raise ValueError(f"actual cost must be a finite non-negative amount, got {actual_usd!r}")
        with self._locked():
            if rid not in self._open:
                raise KeyError(f"reservation {rid} is not open (unknown or already settled)")
            r = self._open[rid]
            self._append({"event": "settle", "id": rid, "time": now_iso(), "worker": r["worker"],
                          "category": r["category"], "reserved_usd": r["usd"], "actual_usd": round(float(actual_usd), 6),
                          "note": note})

    def reconcile(self, rid: str, actual_usd: float, *, note: str, evidence: Any) -> None:
        """Correct the actual cost of a settled reservation (an appended "reconcile" event; the newest counts)."""
        if not (isinstance(actual_usd, (int, float)) and math.isfinite(actual_usd) and actual_usd >= 0):
            raise ValueError(f"actual cost must be a finite non-negative amount, got {actual_usd!r}")
        if not note or evidence in (None, "", {}, []):
            raise ValueError("a reconciliation needs a note and its evidence")
        with self._locked():
            if rid not in self._settled:
                raise KeyError(f"reservation {rid} is not settled")
            s = self._settled[rid]
            self._append({"event": "reconcile", "id": rid, "time": now_iso(), "worker": s["worker"],
                          "category": s["category"], "previous_usd": s["actual_usd"],
                          "actual_usd": round(float(actual_usd), 6), "note": note, "evidence": evidence})

    def settled(self, rid: str) -> dict | None:
        with self._locked():
            return self._settled.get(rid)

    def open_reservations(self, worker_prefix: str | None = None) -> list[dict]:
        with self._locked():
            return [r for r in self._open.values()
                    if worker_prefix is None or r["worker"] == worker_prefix or r["worker"].startswith(worker_prefix + "/")]

    def summary(self, worker_prefix: str | None = None) -> dict:
        """Totals for all workers, or for one worker and its sub-workers (names '<worker>/...')."""
        with self._locked():
            committed, outstanding = self._totals(worker_prefix)
            by_cat: dict[str, Fraction] = {}
            for (w, cat), v in self._committed.items():
                if self._n_settled[(w, cat)] > 0 and self._match(w, worker_prefix):
                    by_cat[cat] = by_cat.get(cat, Fraction()) + v
            return dict(committed=round(committed, 4), outstanding=round(outstanding, 4),
                        committed_by_category={k: round(float(v), 4) for k, v in sorted(by_cat.items())},
                        cap=self.cap, final_reserve=self.final_reserve,
                        available=round(self.cap - self.final_reserve - committed - outstanding, 4))

    def open_chunk(self, worker: str, category: str, usd: float, *, note: str = "",
                   meta: dict[str, Any] | None = None) -> "Chunk":
        """Reserve usd and return the open Chunk (close it with close() or close_in_full())."""
        meta = dict(meta or {})
        return Chunk(self, worker, category, self.reserve(worker, category, usd, note=note, meta=meta), usd, meta)

    @contextmanager
    def chunk(self, worker: str, category: str, usd: float, *, note: str = "",
              meta: dict[str, Any] | None = None) -> Iterator["Chunk"]:
        """Reserve usd, run the block, settle with the costs added to the chunk; a failed block is settled in full."""
        c = self.open_chunk(worker, category, usd, note=note, meta=meta)
        try:
            yield c
        except BaseException:
            c.close_in_full(note=f"failed chunk, kept in full ({c.actual:.4f} USD known)")
            raise
        c.close(note=note)


class RequestsStopped(RuntimeError):
    """A request was about to be sent under a reservation whose work is ending (RequestLog.stop)."""


class RequestLog:
    """The paid requests sent under one reservation (module docstring): sent() before a request goes out, done() once
    its outcome is recorded. A key names one call, whose attempts run one after the other (a grader call id, a
    rollout id): a key with more sent than done lines has one attempt with no recorded outcome. After stop(),
    sent() raises RequestsStopped: once the work is ending, nothing new is sent."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")
        self.stopped = False

    def _write(self, **rec: Any) -> None:
        self._file.write(json.dumps(dict(rec, time=now_iso())) + "\n")
        self._file.flush()  # in the page cache: it survives the death of this process

    def sent(self, kind: str, key: str, usd: float) -> None:
        """Call right before a request is sent (after its place in a concurrency limit is taken). usd: its worst
        case. Raises RequestsStopped after stop()."""
        if self.stopped:
            raise RequestsStopped(f"{kind} request {key} not sent: the work under this reservation is ending")
        self._write(event="sent", kind=kind, key=key, usd=usd)

    def done(self, key: str, usd: float | None = None) -> None:
        """Call once the request's outcome is recorded (a result, a failure, a timeout). usd: what it cost or was
        charged, when the caller has no other record of that."""
        self._write(event="done", key=key, usd=usd)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self._file.close()

    @staticmethod
    def read(path: str | os.PathLike) -> tuple[float, list[dict]]:
        """(the sum of the costs given with done lines, the requests with no outcome: their last sent line, by key).
        A line cut off by the process's death is left out."""
        opened: dict[str, list[dict]] = defaultdict(list)
        recorded = Fraction()
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e["event"] == "sent":
                    opened[e["key"]].append(e)
                elif opened[e["key"]]:
                    opened[e["key"]].pop()
                    recorded += Fraction(e["usd"] or 0.0)
        return float(recorded), [v[-1] for v in opened.values() if v]


class Chunk:
    """An open reservation. add() the actual cost of each call made under it; extend() reserves more before extra work
    (a retry) is dispatched. requests: an optional RequestLog of the paid requests sent under it."""

    def __init__(self, spend: Spend, worker: str, category: str, rid: str, reserved: float, meta: dict):
        self.spend, self.worker, self.category, self.id, self.reserved = spend, worker, category, rid, reserved
        self.meta, self.actual = meta, 0.0
        self.extensions: list[tuple[str, float]] = []
        self.requests: RequestLog | None = None

    def add(self, usd: float) -> None:
        self.actual += usd

    def extend(self, usd: float, *, note: str = "", meta: dict[str, Any] | None = None) -> None:
        """Reserve usd more (raises BudgetExceeded); settled with this chunk. meta: what the extension is for (kept
        on the reservation, e.g. for settling a crashed launch)."""
        rid = self.spend.reserve(self.worker, self.category, usd, note=note,
                                 meta={**self.meta, **(meta or {}), "extends": self.id})
        self.extensions.append((rid, usd))

    @property
    def total_reserved(self) -> float:
        return self.reserved + sum(u for _, u in self.extensions)

    def close(self, actual: float | None = None, *, note: str = "") -> None:
        """Settle with the actual total (default: the sum of add()); extensions settle at 0, their cost is in it."""
        self.spend.settle(self.id, self.actual if actual is None else actual, note=note)
        for rid, _ in self.extensions:
            self.spend.settle(rid, 0.0, note=f"extension of {self.id}; its cost is in that settlement")

    def close_in_full(self, *, note: str = "") -> None:
        self.spend.settle(self.id, self.reserved, note=note)
        for rid, usd in self.extensions:
            self.spend.settle(rid, usd, note=f"extension of {self.id}: {note}")
