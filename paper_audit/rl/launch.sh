#!/usr/bin/env bash
# Run paper_audit/rl/train.py for one run, detached, from a frozen copy of the code, and relaunch it after a crash
# (adapted from iclr_review/rl/launch.sh, branch claude/iclr-review-qwen38, commit 51f3a86).
#
#   bash paper_audit/rl/launch.sh [--dry-run] <out dir> <train.py arguments except --out and --launch-id>
#
# Frozen copy: on the run's first launch, the package paper_audit/ as it is in the checkout (HEAD + uncommitted
# changes + untracked files; ignored files such as .venv left out) is copied to <out>/frozen/paper_audit, with the
# commit, `git status`, `git diff HEAD --binary` of the package and the file list in <out>/frozen/provenance/, and a
# venv is made there with `uv sync --frozen --no-dev` (uv.lock: nothing newer is resolved). Every launch and relaunch
# of the run uses that copy, so the run survives the worktree being removed. New code needs a new run (or deleting
# <out>/frozen before any launch of this run). --dry-run freezes and prints the command without starting. It is for
# a checkout's launch.sh only: given to the launch.sh of a run's frozen copy (<out>/frozen/paper_audit/rl/launch.sh,
# the launcher itself), it is refused (exit 2) and nothing starts. That launch.sh knows what it is from where it is
# on disk (links resolved), however it is called, and it serves its own run only: another <out dir> is refused too
# (exit 2). Both refusals come before anything is made or removed.
#
# The launcher detaches itself (setsid nohup) and, if TINKER_API_KEY is not set, sources
# the environment; keys never go to a file or a command line.
# train.py exit status 0 (finished), 3 (stopped on purpose), 6 (budget), 7 (Tinker refuses calls for the account's
# billing status; train.py wrote STOPPED): no relaunch. 1 (a crash): relaunch after
# 300 s (PAPER_AUDIT_RL_RELAUNCH_DELAY overrides it, for tests), at most 3 times in a row; the count is in
# <out>/relaunch_count (delete it to allow 3 more) and reset when the crashed launch had completed at least 20 steps.
# Any other status (4: refused to start; 2: usage error; a signal): no relaunch; the reason is in the logs.
# Path arguments of train.py (--ledger, --train-file, --eval-file, --big-eval-file, --evals-dir, --openings,
# --branch-from; "--opt value" or "--opt=value") are made absolute against the caller's directory first. They are
# found by their full names: a shortened one (--branch-f) is refused (exit 2) before anything is written, as train.py
# refuses every shortened option.
# A branch (train.py --branch-from <source run folder>) writes nothing into its source's folder: an <out dir> that is
# that folder or in it is refused (exit 2) before anything is written, with --dry-run too.
# Logs: <out>/launcher.log (freezing, one line per launch and exit), <out>/train_<launch id>.log (train.py's output).
# Stop cleanly: touch <out>/STOP (the run stops before its next step, with a checkpoint, and removes STOP; move
# STOPPED away and launch again to go on). Stop at once: kill the launcher (pid in <out>/launcher.pid), then train.py
# (pid in <out>/train.pid).
set -u
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; shift; fi
if [ "$#" -lt 1 ]; then sed -n '2,8p' "$0" >&2; exit 2; fi
CALLER_DIR="$(pwd)"
abspath() { case "$1" in /*) realpath -m -- "$1" ;; *) realpath -m -- "$CALLER_DIR/$1" ;; esac; }
OUT="$(abspath "$1")"
shift
PATH_OPTS=(--ledger --train-file --eval-file --big-eval-file --evals-dir --openings --branch-from)
RESOLVED=()
next=""
for a in "$@"; do
  if [ "$next" = path ]; then RESOLVED+=("$(abspath "$a")"); next=""; continue; fi
  case "$a" in
    --out|--out=*|--launch-id|--launch-id=*) echo "launch.sh sets --out and --launch-id itself" >&2; exit 2 ;;
  esac
  name="${a%%=*}"
  kind=other  # path: one of PATH_OPTS; or the path option that the argument's name is the beginning of
  for o in "${PATH_OPTS[@]}"; do
    if [ "$name" = "$o" ]; then kind=path; break; fi
    # a shortened path option would get past the handling of paths here and the check of a branch's source below
    case "$name" in --?*) case "$o" in "$name"?*) kind="$o" ;; esac ;; esac
  done
  case "$kind" in
    other) RESOLVED+=("$a") ;;
    path) if [ "$a" = "$name" ]; then RESOLVED+=("$a"); next="path"; else RESOLVED+=("$name=$(abspath "${a#*=}")"); fi ;;
    *) echo "launch.sh refuses: $name is short for $kind; give train.py's options in full" >&2; exit 2 ;;
  esac
done
set -- ${RESOLVED[@]+"${RESOLVED[@]}"}
# A branch's source run folder (absolute by now): nothing below may write into it.
BRANCH_FROM=""
prev=""
for a in "$@"; do
  if [ "$prev" = --branch-from ]; then BRANCH_FROM="$a"; fi
  case "$a" in --branch-from=*) BRANCH_FROM="${a#*=}" ;; esac
  prev="$a"
done
if [ -n "$BRANCH_FROM" ]; then
  case "$OUT/" in
    "$BRANCH_FROM"/*)
      echo "launch.sh refuses: the out dir $OUT is the folder of the branch's source run $BRANCH_FROM or in it" >&2
      exit 2 ;;
  esac
fi
HERE="$(cd "$(dirname "$0")" && pwd -P)"  # this script's folder, links resolved (as OUT is)
# Whether this is the launcher of a run's frozen copy is told from where the script is, not from <out dir>: a frozen
# copy is <run>/frozen/paper_audit/rl, with the freeze's provenance folder beside the package.
SELF_RUN=""
case "$HERE" in
  */frozen/paper_audit/rl)
    if [ -d "$HERE/../../provenance" ]; then SELF_RUN="$(cd "$HERE/../../.." && pwd -P)"; fi ;;
esac
if [ -n "$SELF_RUN" ]; then
  # It has no dry run: it is the launcher, and would go on and start the run.
  if [ "$DRY_RUN" = 1 ]; then
    echo "launch.sh refuses: --dry-run was given to the launcher of the frozen copy of the run $SELF_RUN, which starts the run; for a dry run, call the launch.sh of a checkout with --dry-run" >&2
    exit 2
  fi
  if [ "$OUT" != "$SELF_RUN" ]; then
    echo "launch.sh refuses: this is the launcher of the run $SELF_RUN (its frozen copy) and was given the out dir $OUT; launch another run with the launch.sh of a checkout" >&2
    exit 2
  fi
fi
FROZEN="$OUT/frozen"
PKG="$FROZEN/paper_audit"
MAX_RELAUNCHES=3
RESET_AFTER_STEPS=20
RELAUNCH_DELAY="${PAPER_AUDIT_RL_RELAUNCH_DELAY:-300}"
mkdir -p "$OUT"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/launcher.log"; }

if [ -z "$SELF_RUN" ]; then
  if [ ! -e "$FROZEN/READY" ]; then
    rm -rf "$FROZEN"  # an earlier freeze that did not finish
    mkdir -p "$FROZEN/provenance"
    REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
    REL="$(git -C "$HERE/.." rev-parse --show-prefix)"; REL="${REL%/}"  # paper_audit
    git -C "$REPO" rev-parse HEAD > "$FROZEN/provenance/git_commit.txt"
    git -C "$REPO" status --porcelain > "$FROZEN/provenance/git_status.txt"
    git -C "$REPO" diff HEAD --binary -- "$REL" > "$FROZEN/provenance/git_diff_HEAD.patch"
    git -C "$REPO" ls-files --others --exclude-standard -- "$REL" > "$FROZEN/provenance/untracked.txt"
    echo "$REPO" > "$FROZEN/provenance/source_checkout.txt"
    (cd "$REPO" && git ls-files -z --cached --others --exclude-standard -- "$REL") |
      while IFS= read -r -d '' f; do
        if [ -f "$REPO/$f" ]; then
          mkdir -p "$FROZEN/$(dirname "$f")"
          cp -p "$REPO/$f" "$FROZEN/$f"
          echo "$f" >> "$FROZEN/provenance/files.txt"
        fi
      done
    (cd "$FROZEN" && tr '\n' '\0' < provenance/files.txt | xargs -0 sha256sum) > "$FROZEN/provenance/code_sha256.txt"
    log "froze $(wc -l < "$FROZEN/provenance/files.txt") files of $REPO/$REL at $(cat "$FROZEN/provenance/git_commit.txt") (+ diff, untracked) into $FROZEN"
    if ! uv sync --frozen --no-dev --project "$PKG" >> "$OUT/launcher.log" 2>&1; then
      log "uv sync of the frozen copy failed; not launching"
      echo "uv sync of the frozen copy failed (see $OUT/launcher.log)" >&2
      exit 5
    fi
    uv pip freeze --python "$PKG/.venv/bin/python" > "$FROZEN/provenance/uv_packages.txt" 2>> "$OUT/launcher.log"
    touch "$FROZEN/READY"
  fi
  if [ "$DRY_RUN" = 1 ]; then
    echo "dry run: frozen copy ready in $PKG; would run (detached, with relaunches):"
    printf '%q ' "$PKG/.venv/bin/python" -I "$PKG/rl/train.py" --out "$OUT" --launch-id "<time>" "$@"; echo
    exit 0
  fi
  setsid nohup bash "$PKG/rl/launch.sh" "$OUT" "$@" > /dev/null 2>&1 < /dev/null &
  echo "launched detached (launcher pid $!): logs $OUT/launcher.log and $OUT/train_<launch id>.log"
  exit 0
fi

# Here: the frozen copy's launcher, detached.
if [ -z "${TINKER_API_KEY:-}" ]; then echo "ERROR: TINKER_API_KEY must be set in the environment" >&2; exit 2; fi
echo $$ > "$OUT/launcher.pid"
while true; do
  launch_id="$(date -u +%Y%m%dT%H%M%SZ)"
  log "launch $launch_id from $PKG: train.py --out $OUT $*"
  "$PKG/.venv/bin/python" -I "$PKG/rl/train.py" --out "$OUT" --launch-id "$launch_id" "$@" \
    >> "$OUT/train_$launch_id.log" 2>&1 < /dev/null
  status=$?
  log "launch $launch_id exited with status $status"
  if [ "$status" -ne 1 ]; then
    exit "$status"
  fi
  done_steps="$(grep -c -- "\"launch_id\": \"$launch_id\"" "$OUT/steps.jsonl" 2>/dev/null)"
  if [ "${done_steps:-0}" -ge "$RESET_AFTER_STEPS" ]; then
    log "launch $launch_id had completed $done_steps steps (>= $RESET_AFTER_STEPS): relaunch count reset"
    echo 0 > "$OUT/relaunch_count"
  fi
  n="$(cat "$OUT/relaunch_count" 2>/dev/null || echo 0)"
  if [ "$n" -ge "$MAX_RELAUNCHES" ]; then
    log "relaunch limit ($MAX_RELAUNCHES) reached; not relaunching"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) relaunch limit ($MAX_RELAUNCHES) reached after launch $launch_id exited with status 1" > "$OUT/STOPPED"
    exit 1
  fi
  echo $((n + 1)) > "$OUT/relaunch_count"
  log "relaunch $((n + 1)) of $MAX_RELAUNCHES in $RELAUNCH_DELAY s"
  sleep "$RELAUNCH_DELAY"
done
