"""Names the evaluation folders whose records hold a policy answer that no result row refers to.

An evaluation writes each policy answer to records.jsonl when it arrives and the answer's result row after its
judgments. Since evaluate.py goes on from its records after an interruption, every policy record ends up in a
result row. A folder with policy records that no result row names was resumed by the code from before that (which
drew the prompt again, so the answers in its results are not the first ones the model gave), had a prompt change,
or is still running.

    python -I paper_audit/rl/check_evals.py <folder> [<folder> ...]

Each folder is an evaluation folder, or one that holds some anywhere below it (a run folder, its evals folder; a
run's frozen code copy is not searched). Reads only. Prints one line per evaluation folder with such records (how
many, and the first ids) and a last line with the totals. Exit status 1 when there is such a folder, else 0.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_audit.rl.evaluate import unreferenced_policy_records  # noqa: E402


def eval_folders(folder: Path) -> list[Path]:
    """The evaluation folders in or below a folder: those with meta.json and records.jsonl."""
    found = [f.parent for f in folder.rglob("records.jsonl") if "frozen" not in f.relative_to(folder).parts]
    return sorted(d for d in found if (d / "meta.json").exists())


def unreferenced(folders: list[Path]) -> dict[str, list[str]]:
    """evaluation folder -> the ids of its policy records that no result row names, for the folders that have
    some."""
    out = {}
    for folder in folders:
        for d in eval_folders(Path(folder).resolve()):
            ids = [p["record_id"] for p in unreferenced_policy_records(d / "records.jsonl")]
            if ids:
                out[str(d)] = ids
    return out


def main(argv: list[str] | None = None) -> int:
    folders = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if not folders:
        print(__doc__, file=sys.stderr)
        return 2
    n_checked = sum(len(eval_folders(f.resolve())) for f in folders)
    found = unreferenced(folders)
    for d, ids in found.items():
        print(f"{d}: {len(ids)} policy records that no result row refers to, e.g. {ids[:3]}")
    print(f"{n_checked} evaluation folders checked; {len(found)} with policy records that no result row refers to "
          f"({sum(map(len, found.values()))} records)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
