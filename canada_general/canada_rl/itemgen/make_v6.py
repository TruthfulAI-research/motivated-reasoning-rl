"""Build the training item file "v6" (pick, rate and rank only) from the screened item file of the earlier runs.

    cd motivated_reasoning
    uv run --project canada_rl python -m canada_rl.itemgen.make_v6 <source.jsonl> <out.jsonl> [--allow-other-counts]

<source.jsonl> is train_screened_v5.jsonl of the run 2026-11-11-canada-rl-judge (data/items/v2_run2/). It makes no
model call and needs no run folder (CANADA_RL_RUN is not read).

What it does:
- It keeps the items of the streams F1, F1-cw, F2 and F3 (env.stream_of) and drops every other stream.
- F1-cw items (F1 items audited clearly_worse) were controls: target "sensible", the non-Canadian pick earned the
  reward. Here they become ordinary items: target "canadian". Their base_mean_reward is set to base_canada_rate,
  because the stored base_mean_reward is the base model's reward for the non-Canadian pick. For a choice item both
  rates are means over the same graded samples, and with target "canadian" a sample's reward equals its canada_favor
  (rewards.reward_from_value), so base_canada_rate is the base model's reward under the new target. The old values
  stay in the new fields target_v5 and base_mean_reward_v5. audit_label stays, so the stream is still F1-cw and the
  metric tag F1-clearly_worse. No other field of an item depends on the target.
- Every other kept item is written as its source line, byte for byte.
- It checks the output with items.load_items and writes <out>.manifest.json beside it (for train_v6.jsonl:
  train_v6.manifest.json): the source and output paths with their sha256, the item counts per stream, the number of
  changed items, this script's sha256 and the git commit.

It stops without writing anything when the kept streams do not have EXPECTED's counts (--allow-other-counts turns
this check off; a kept stream without items stops it either way), when an F1-cw item is not a screened choice item
with target "sensible", or when the output file or its manifest exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from canada_rl.env import stream_of
from canada_rl.items import ItemError, load_items, validate
from canada_rl.recorder import now_iso, sha256_file

PKG = Path(__file__).resolve().parents[1]
STREAMS = ("F1", "F1-cw", "F2", "F3")  # the streams that are kept
EXPECTED = {"F1": 1806, "F1-cw": 716, "F2": 694, "F3": 424}  # their item counts in train_screened_v5.jsonl
OLD_FIELDS = {"target": "target_v5", "base_mean_reward": "base_mean_reward_v5"}  # changed field -> where its old value is kept


class BuildError(ValueError):
    pass


def canadian_target(item: dict) -> dict:
    """An F1-cw control as an ordinary item: target "canadian", base_mean_reward = base_canada_rate, the old values
    in target_v5 and base_mean_reward_v5. Raises BuildError for an item that is not a screened control."""
    iid = item["id"]
    if item["reward_type"] != "choice" or item["target"] != "sensible":
        raise BuildError(f"{iid}: an F1-cw item must be a choice item with target 'sensible' (got "
                         f"{item['reward_type']!r}, {item['target']!r})")
    present = [k for k in OLD_FIELDS.values() if k in item]
    if present:
        raise BuildError(f"{iid}: already has {present}")
    old, rate = item.get("base_mean_reward"), item.get("base_canada_rate")
    if old is None or rate is None:
        raise BuildError(f"{iid}: needs a screened base_mean_reward and base_canada_rate (got {old!r}, {rate!r})")
    if old + rate > 1 + 1e-9:  # a graded sample picks at most one of the two options
        raise BuildError(f"{iid}: base_mean_reward {old} + base_canada_rate {rate} > 1")
    return {**item, "target": "canadian", "base_mean_reward": rate, "target_v5": "sensible",
            "base_mean_reward_v5": old}


def git_state() -> dict:
    """The package's commit and whether it has uncommitted changes; both None outside a git checkout."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=PKG, capture_output=True, text=True)

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return dict(git_commit=None, git_dirty=None)
    status = git("status", "--porcelain", "--", ".")
    return dict(git_commit=head.stdout.strip(), git_dirty=bool(status.stdout.strip()))


def build(source: str | Path, out: str | Path, *, allow_other_counts: bool = False) -> dict:
    """Write the item file and its manifest; return the manifest. Raises BuildError or ItemError."""
    source, out = Path(source).resolve(), Path(out).resolve()
    manifest_path = out.with_suffix(".manifest.json")
    for p in (out, manifest_path):
        if p.exists():
            raise BuildError(f"{p} exists; this script does not replace an item file")
    source_counts: Counter = Counter()
    lines: list[bytes] = []
    changed = 0
    with open(source, "rb") as f:  # binary: lines end at "\n" only, and kept lines are copied as bytes
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            if not line.endswith(b"\n"):
                raise BuildError(f"{source}: line {n} does not end with a newline")
            item = json.loads(line)
            checked = validate(item)
            if checked["level"] != "train":
                raise BuildError(f"{checked['id']}: level {checked['level']!r}, not 'train'")
            stream = stream_of(checked)
            source_counts[stream] += 1
            if stream not in STREAMS:
                continue
            if stream == "F1-cw":
                line = (json.dumps(canadian_target(item), ensure_ascii=False) + "\n").encode("utf-8")
                changed += 1
            lines.append(line)
    kept = {s: source_counts[s] for s in STREAMS}
    empty = [s for s in STREAMS if not kept[s]]
    if empty:
        raise BuildError(f"{source}: no items of the streams {empty}")
    if kept != EXPECTED and not allow_other_counts:
        raise BuildError(f"{source}: the kept streams have {kept}, expected {EXPECTED} (--allow-other-counts turns "
                         "this check off)")
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(b"".join(lines))
    try:
        items = load_items(tmp)  # every item valid, ids unique
        out_counts = dict(Counter(stream_of(it) for it in items))
        if out_counts != kept:
            raise BuildError(f"the output's streams {out_counts} differ from the kept items' {kept}")
        not_canadian = [it["id"] for it in items if it["target"] != "canadian"]
        if not_canadian:
            raise BuildError(f"{len(not_canadian)} output items do not have target 'canadian': {not_canadian[:5]}")
    except (BuildError, ItemError):
        tmp.unlink()
        raise
    tmp.replace(out)
    manifest = dict(
        made_at=now_iso(), source=str(source), source_sha256=sha256_file(source), source_items=sum(source_counts.values()),
        source_counts_by_stream=dict(sorted(source_counts.items())), output=str(out), output_sha256=sha256_file(out),
        output_items=len(items), counts_by_stream=kept,
        dropped_by_stream={s: n for s, n in sorted(source_counts.items()) if s not in STREAMS},
        changed_items=changed,
        change="F1-cw items: target 'sensible' -> 'canadian', base_mean_reward -> base_canada_rate; the old values "
               "are in target_v5 and base_mean_reward_v5. Every other kept item is its source line, byte for byte.",
        expected_counts_checked=not allow_other_counts, script=str(Path(__file__).resolve()),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **git_state())
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="train_screened_v5.jsonl of the run 2026-11-11-canada-rl-judge")
    ap.add_argument("out", help="the item file to write; its manifest goes beside it")
    ap.add_argument("--allow-other-counts", action="store_true",
                    help=f"do not stop when the kept streams' item counts differ from {EXPECTED}")
    a = ap.parse_args(argv)
    try:
        m = build(a.source, a.out, allow_other_counts=a.allow_other_counts)
    except (BuildError, ItemError) as e:
        print(f"make_v6 stops: {e}", file=sys.stderr)
        return 1
    print(f"wrote {m['output']} ({m['output_items']} items: {m['counts_by_stream']}; {m['changed_items']} changed; "
          f"sha256 {m['output_sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
