#!/usr/bin/env bash
# Run canada_rl.train for one run from a frozen copy of the code, and relaunch it after a crash, at most 3 times per
# run (PLAN.md "Graders").
#
#   cd canada_general
#   setsid nohup bash canada_rl/launch.sh <out dir> <train.py arguments except --out> > /dev/null 2>&1 &
#
# With an output judge, the train.py arguments include (README "Training with an output judge"):
#   --judge gpt-6.1-terra:low --judge-penalty 2.0 --judge-exempt-tags F5-ctrl [--judge-concurrency 64]
# or, for a score judge:
#   --judge Qwen/Qwen3.8-27B:low --judge-kind reasoning_quality_02 --judge-weight 2.0 [--judge-concurrency 64]
# and for a long run with in-loop evals: --restart-after-evals 1 [--checkpoint-prefix <text>].
#
# Frozen copy: on the run's first launch, the package as it is in the checkout (HEAD + uncommitted changes + untracked
# files; ignored files such as .venv and _gen/ left out) is copied to <out>/frozen/canada_general/canada_rl, with
# the commit, `git status`, `git diff HEAD --binary` and the file list in <out>/frozen/provenance/, and a venv is made
# there with `uv sync --frozen` (uv.lock). The launcher then re-executes itself from that copy, and every launch and
# relaunch of the run uses it, so the run survives the worktree being removed or its .venv rebuilt. New code needs a
# new run (or deleting <out>/frozen before any launch of this run has happened).
#
# train.py exit status 0 (finished) or 3 (stopped on purpose: a guard, an evaluator, the budget): no relaunch.
# Exit status 7 (a planned restart, train.py --restart-after-evals N: the process has run N in-loop evals and the next
# one is due): the next process is started at once in the same folder, with a new launch id; it resumes from the
# periodic checkpoint saved at that step. This is not a crash: it does not count as a relaunch, and it sets
# <out>/relaunch_count to 0 (the launch completed its segment). A launch that exits with 7 without a line of its own
# in <out>/steps.jsonl made no progress: the launcher writes <out>/STOPPED and exits with 7 instead of looping.
# Exit status 8 (a judge outage: the output judge's failures passed one of the step's limits, nothing was trained on):
# no relaunch until the judge answers again. Every CANADA_RL_JUDGE_CHECK_DELAY seconds (600) the launcher runs
# `train.py <the run's arguments> --judge-recovery-check` (3 judge calls; output in <out>/judge_check.log), at most
# CANADA_RL_JUDGE_CHECKS times (12): 2 hours of waiting, plus up to 2 minutes for each check whose call gets no answer
# (the judge config's timeout), so at most about 2.5 hours; with the Tinker judge Qwen/Qwen3.8-27B:low, whose requests
# time out after 15 minutes, at most about 5 hours. When a check passes, the run is relaunched at once. A
# recovered outage is not a crash and does not count toward the 3 relaunches; it has its own count,
# <out>/outage_relaunch_count, of at most 6 in a row (reset like the other: by a planned restart or a launch that
# completed 20 steps). The launcher's own exit statuses for outages:
#   8: no recovery check passed. No STOPPED: start the launcher again with the same command once the judge is back.
#   9: 6 recovered outages in a row were followed by another. STOPPED is written (after settling the ledger): the
#      judge answers single calls but fails under the run's load; look at <out>/judge_outages.jsonl before a
#      continuation (a lower --judge-concurrency, or other outage limits, which may be changed in the same folder).
#   6: the budget refused a recovery check's reservation.
# Changing --judge-concurrency or --max-sampling-concurrency (they change speed only, and train.py accepts a new value
# in the same folder): the launcher passes its own arguments to every process, so kill the launcher only (pid in
# <out>/launcher.pid), let train.py end at its next planned restart (exit 7; nothing restarts it then) or kill it too
# (the step in progress is lost), and start the launcher again with the new value. A second launcher started while
# train.py still runs gets status 4 (the folder's lock) and exits.
# Exit status 1 (a Python exception, e.g. a grader call that failed after its retries): relaunch from the last saved
# state after 300 s (a Tinker stall that failed the step has time to clear; CANADA_RL_RELAUNCH_DELAY overrides it, for
# tests), at most 3 times in a row; the count is kept in
# <out>/relaunch_count (delete it to allow 3 more) and reset to 0 when the launch that crashed had completed at least
# 20 steps (its lines in <out>/steps.jsonl), so occasional crashes over a long run do not use the relaunches up.
# Before the launcher writes <out>/STOPPED itself (the relaunch limit, a planned restart without progress), it runs
# `train.py <the run's arguments> --settle-crashed`: the reservations the last launch left open on the ledger are
# settled from its records (train.py refuses a folder with STOPPED, so no later launch would settle them, and they
# would count against a continuation's limit). The launcher saves no weights: STOPPED names the last checkpoint
# without expiry (a periodic one, every --save-every steps), from which a continuation in a new folder starts; a
# newer rolling checkpoint expires 2 hours after it was saved.
# Any other status (4: train.py refused to start, e.g. bad items or a DONE/STOPPED marker; 6: the budget refused a
# reservation; 2: usage error; killed by a signal): no relaunch.
# Paths: <out> and the path arguments of train.py (--items, --ledger, --entity-cache-dir, --init-parent, as
# "--opt value" or "--opt=value") are made absolute against the caller's directory before anything else, because
# train.py runs inside the frozen copy.
# Logs: <out>/launcher.log (freezing, one line per launch and exit), <out>/train_<launch id>.log (train.py's output).
# To stop the run: kill the launcher (pid in <out>/launcher.pid), then train.py (pid in <out>/train.pid).
set -u
CALLER_DIR="$(pwd)"
abspath() { case "$1" in /*) realpath -m -- "$1" ;; *) realpath -m -- "$CALLER_DIR/$1" ;; esac; }
OUT="$(abspath "$1")"
shift
RESOLVED=()
next=""
for a in "$@"; do  # train.py's path arguments -> absolute (--items takes one or more paths)
  case "$next" in
    path) RESOLVED+=("$(abspath "$a")"); next=""; continue ;;
    items) if [[ "$a" != --* ]]; then RESOLVED+=("$(abspath "$a")"); continue; fi; next="" ;;
  esac
  case "$a" in
    --items) RESOLVED+=("$a"); next="items" ;;
    --ledger|--entity-cache-dir|--init-parent) RESOLVED+=("$a"); next="path" ;;
    --items=*|--ledger=*|--entity-cache-dir=*|--init-parent=*) RESOLVED+=("${a%%=*}=$(abspath "${a#*=}")") ;;
    *) RESOLVED+=("$a") ;;
  esac
done
set -- ${RESOLVED[@]+"${RESOLVED[@]}"}
HERE="$(cd "$(dirname "$0")" && pwd)"
FROZEN="$OUT/frozen"
FROZEN_PARENT="$FROZEN/canada_general"
# Existing sandbox runs keep the package layout they were frozen with.
if [ -e "$FROZEN/READY" ] && [ ! -d "$FROZEN_PARENT" ] && [ -d "$FROZEN/motivated_reasoning/canada_rl" ]; then
  FROZEN_PARENT="$FROZEN/motivated_reasoning"
fi
PKG="$FROZEN_PARENT/canada_rl"
MAX_RELAUNCHES=3
MAX_OUTAGE_RELAUNCHES=6
RESET_AFTER_STEPS=20
RELAUNCH_DELAY="${CANADA_RL_RELAUNCH_DELAY:-300}"
JUDGE_CHECK_DELAY="${CANADA_RL_JUDGE_CHECK_DELAY:-600}"
JUDGE_CHECKS="${CANADA_RL_JUDGE_CHECKS:-12}"
mkdir -p "$OUT"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$OUT/launcher.log"; }
# Write <out>/STOPPED with the reason ($1; the run's arguments follow): first settle what the last launch left open
# on the ledger, and add what that prints (what it settled, the checkpoint a continuation starts from).
write_stopped() {
  local reason="$1" note
  shift
  if note="$(cd "$FROZEN_PARENT" && "$PKG/.venv/bin/python" -m canada_rl.train --out "$OUT" "$@" \
             --settle-crashed 2>> "$OUT/launcher.log")"; then
    log "settled the last launch's open reservations before STOPPED"
  else
    note="The last launch's open reservations could not be settled (see launcher.log); run train.py with the run's arguments and --settle-crashed."
    log "settling the last launch's open reservations failed"
  fi
  printf '%s %s\n%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$reason" "$note" > "$OUT/STOPPED"
}

if [ "$HERE" != "$PKG" ]; then
  if [ ! -e "$FROZEN/READY" ]; then
    rm -rf "$FROZEN"  # an earlier freeze that did not finish
    mkdir -p "$FROZEN/provenance"
    REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
    REL="$(git -C "$HERE" rev-parse --show-prefix)"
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
    log "froze $(wc -l < "$FROZEN/provenance/files.txt") files of $REPO/$REL at $(cat "$FROZEN/provenance/git_commit.txt") (+ diff, untracked) into $FROZEN"
    if ! uv sync --frozen --project "$PKG" >> "$OUT/launcher.log" 2>&1; then
      log "uv sync of the frozen copy failed; not launching"
      exit 5
    fi
    touch "$FROZEN/READY"
  fi
  exec bash "$PKG/launch.sh" "$OUT" "$@"
fi

echo $$ > "$OUT/launcher.pid"
while true; do
  launch_id="$(date -u +%Y%m%dT%H%M%SZ)"
  log "launch $launch_id from $PKG: train.py --out $OUT $*"
  (cd "$FROZEN_PARENT" && "$PKG/.venv/bin/python" -m canada_rl.train --out "$OUT" \
     --launch-id "$launch_id" "$@") >> "$OUT/train_$launch_id.log" 2>&1
  status=$?
  log "launch $launch_id exited with status $status"
  done_steps="$(grep -c -- "\"launch_id\": \"$launch_id\"" "$OUT/steps.jsonl" 2>/dev/null)"
  if [ "$status" -eq 7 ]; then
    if [ "${done_steps:-0}" -lt 1 ]; then
      log "launch $launch_id asked for a planned restart without completing a step; not restarting"
      write_stopped "launch $launch_id exited with status 7 (planned restart) without completing a step" "$@"
      exit 7
    fi
    log "launch $launch_id ended for a planned restart after $done_steps steps: starting the next process; relaunch counts reset"
    echo 0 > "$OUT/relaunch_count"
    echo 0 > "$OUT/outage_relaunch_count"
    sleep 1  # launch ids are per second: the next one must differ
    continue
  fi
  if [ "$status" -eq 8 ]; then
    if [ "${done_steps:-0}" -ge "$RESET_AFTER_STEPS" ]; then
      echo 0 > "$OUT/outage_relaunch_count"
    fi
    n="$(cat "$OUT/outage_relaunch_count" 2>/dev/null || echo 0)"
    if [ "$n" -ge "$MAX_OUTAGE_RELAUNCHES" ]; then
      log "another judge outage after $MAX_OUTAGE_RELAUNCHES recovered ones in a row; not relaunching"
      write_stopped "judge outage after $MAX_OUTAGE_RELAUNCHES recovered outages in a row (launch $launch_id exited with status 8): the judge answers the recovery checks but fails under the run's load" "$@"
      exit 9
    fi
    recovered=0
    k=1
    while [ "$k" -le "$JUDGE_CHECKS" ]; do
      log "judge outage: recovery check $k of $JUDGE_CHECKS in $JUDGE_CHECK_DELAY s"
      sleep "$JUDGE_CHECK_DELAY"
      (cd "$FROZEN_PARENT" && "$PKG/.venv/bin/python" -m canada_rl.train --out "$OUT" \
         --launch-id "$launch_id" "$@" --judge-recovery-check) >> "$OUT/judge_check.log" 2>&1
      check=$?
      log "judge recovery check $k exited with status $check"
      if [ "$check" -eq 0 ]; then
        recovered=1
        break
      fi
      if [ "$check" -eq 6 ]; then
        log "the budget refused the recovery check's reservation: not a judge outage; not relaunching"
        exit 6
      fi
      k=$((k + 1))
    done
    if [ "$recovered" -ne 1 ]; then
      log "the judge did not recover in $JUDGE_CHECKS checks; not relaunching (start the launcher again when it is back)"
      exit 8
    fi
    echo $((n + 1)) > "$OUT/outage_relaunch_count"
    log "the judge answers again: relaunching (recovered outage $((n + 1)) of at most $MAX_OUTAGE_RELAUNCHES in a row)"
    sleep 1  # launch ids are per second: the next one must differ
    continue
  fi
  if [ "$status" -ne 1 ]; then
    exit "$status"
  fi
  if [ "${done_steps:-0}" -ge "$RESET_AFTER_STEPS" ]; then
    log "launch $launch_id had completed $done_steps steps (>= $RESET_AFTER_STEPS): relaunch count reset (and the outage count)"
    echo 0 > "$OUT/relaunch_count"
    echo 0 > "$OUT/outage_relaunch_count"
  fi
  n="$(cat "$OUT/relaunch_count" 2>/dev/null || echo 0)"
  if [ "$n" -ge "$MAX_RELAUNCHES" ]; then
    log "relaunch limit ($MAX_RELAUNCHES) reached; not relaunching"
    write_stopped "relaunch limit ($MAX_RELAUNCHES) reached after launch $launch_id exited with status $status" "$@"
    exit "$status"
  fi
  echo $((n + 1)) > "$OUT/relaunch_count"
  log "relaunch $((n + 1)) of $MAX_RELAUNCHES in $RELAUNCH_DELAY s"
  sleep "$RELAUNCH_DELAY"
done
