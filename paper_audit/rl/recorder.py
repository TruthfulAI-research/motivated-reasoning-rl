"""Copied from iclr_review/rl/recorder.py (branch claude/iclr-review-qwen38, commit 51f3a86), which is a copy of
motivated_reasoning/canada_rl/recorder.py (commit 8ca1209), with the package name in imports changed. Added here:
complete_lines and cut_partial_line, for a JSONL file whose last line a kill cut off.

Recording of every model call (the experiment rule: prompt, reply and all reasoning stored in full, never truncated).

Recorder: an append-only JSONL file. Each write takes an exclusive file lock, appends one line and flushes, so several
processes may share a file. Every record gets a record_id (the caller's stable id, or a fresh uuid) that is unique in
this process, and a written_at time. Model-produced texts go under "model_text" as {text, sha256, length}
(text_field); nothing is ever shortened.

append_gzip_jsonl: writes a list of records as one gzip member appended to a file (used for per-step training
rollouts). A crash can only lose the member being written; earlier members stay readable (gzip.open reads all members).
"""

from __future__ import annotations

import datetime
import fcntl
import gzip
import hashlib
import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def text_field(s: str | None) -> dict:
    """{text, sha256, length} for a model-produced text (all null when there is no text)."""
    if s is None:
        return {"text": None, "sha256": None, "length": None}
    return {"text": s, "sha256": hashlib.sha256(s.encode("utf-8")).hexdigest(), "length": len(s)}


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Recorder:
    """Append-only JSONL record store for model calls."""

    def __init__(self, path: str | os.PathLike, **context: Any):
        """context: fields added to every record (e.g. run, worker, launch_id)."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.context = context
        self._ids: set[str] = set()

    def new_id(self, prefix: str | None = None) -> str:
        u = uuid.uuid4().hex
        return f"{prefix}-{u}" if prefix else u

    def write(self, record: dict, model_text: dict[str, str | None] | None = None) -> str:
        """Append one record. model_text: name -> model-produced text, stored with sha256 and length.
        Returns the record_id."""
        rec = {**self.context, **record}
        rid = rec.get("record_id") or self.new_id()
        if rid in self._ids:
            raise ValueError(f"duplicate record_id {rid} in {self.path}")
        self._ids.add(rid)
        rec["record_id"] = rid
        rec["written_at"] = now_iso()
        if model_text:
            rec["model_text"] = {k: text_field(v) for k, v in model_text.items()}
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(line)
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        return rid


def append_gzip_jsonl(path: str | os.PathLike, records: list[dict]) -> None:
    """Append records as one gzip member (one JSON object per line)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records).encode("utf-8")
    with open(path, "ab") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(gzip.compress(data))
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def complete_lines(path: str | os.PathLike) -> Iterator[str]:
    """The complete lines (those that end with a newline) of a JSONL file that is appended to, each with its
    newline. An incomplete last line, a write that a kill cut off or one that is being made now, is left out,
    also when it ends inside a multi-byte character. Changes nothing: for readers that do not hold the writer's
    lock. Nothing when the file does not exist."""
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        for raw in f:
            if raw.endswith(b"\n"):
                yield raw.decode("utf-8")


def cut_partial_line(path: Path) -> int:
    """If a JSONL file ends with an incomplete line (a write cut off by a crash), move those bytes to
    <name>.cut (appended, each cut on its own line) and cut the file back to its last complete line, so that the
    next append starts a new line. Only for the file's writer, under the lock its writers take: the incomplete
    bytes of a live writer must not be cut. Returns the number of bytes cut."""
    if not path.exists():
        return 0
    with open(path, "rb+") as f:
        size = f.seek(0, 2)
        end, tail = size, b""
        while end > 0 and b"\n" not in tail:  # read backwards until the last newline
            start = max(0, end - 65536)
            f.seek(start)
            tail = f.read(end - start) + tail
            end = start
        keep = end + tail.rfind(b"\n") + 1  # 0 when the file has no newline at all
        cut = size - keep
        if cut:
            f.seek(keep)
            with open(path.with_name(path.name + ".cut"), "ab") as side:
                side.write(f.read(cut) + b"\n")
            f.truncate(keep)
    return cut
