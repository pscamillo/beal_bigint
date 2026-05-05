#!/bin/bash
# long_run.sh — production wrapper for beal_bigint (M7.1)
#
# Sets up checkpoint + hits persistence + line-buffered output for runs
# that may take hours/overnight. Survives Ctrl-C and OS crashes.
# Auto-resumes if checkpoint exists; pass --restart to start fresh.
#
# Usage:
#   ./scripts/long_run.sh <bound> <expmin> <expmax> [extra_flags...]
#
# Examples:
#   ./scripts/long_run.sh 100000 3 15 --raw                  # start (or auto-resume)
#   ./scripts/long_run.sh 100000 3 15 --raw --restart        # discard checkpoint, fresh
#
# Defaults applied automatically:
#   --skip-gmp-verify     : trust Solinas+Knuth (validated zero FPs across 6 tiers)
#   --result-file PATH    : auto-derived from bound/exps
#   --checkpoint PATH     : auto-derived (enables incremental hits + auto-resume)
#   --ledger PATH         : results/coverage_ledger.csv
#   stdbuf -oL            : line-buffered stdout (real-time progress in tee)

set -e

if [ "$#" -lt 3 ]; then
    cat <<EOF
Usage: $0 <bound> <expmin> <expmax> [extra_flags...]

Examples:
  $0 100000 3 15 --raw                # start (or auto-resume if checkpoint exists)
  $0 100000 3 15 --raw --restart      # discard old checkpoint, start fresh
  $0 50000 3 15 --raw --max-Amax=50000000

To monitor in another terminal:
  tail -f results/prod_b<BOUND>_e<EXPMIN>-<EXPMAX>.log

To stop cleanly (preserves resume state):
  pkill -INT beal_bigint   # waits for current (C,z), saves, exits

To resume after stop: just re-run the same command (no --resume needed).
To start fresh after stop: add --restart to the command.
EOF
    exit 1
fi

BOUND=$1
EXPMIN=$2
EXPMAX=$3
shift 3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if [ ! -x "./beal_bigint" ]; then
    echo "ERROR: beal_bigint binary not found. Run 'make ARCH=sm_120' first."
    exit 1
fi

mkdir -p results

LABEL="prod_b${BOUND}_e${EXPMIN}-${EXPMAX}"
RESULT_FILE="results/${LABEL}.txt"
LOG_FILE="results/${LABEL}.log"
CHECKPOINT_FILE="results/${LABEL}.checkpoint"
HITS_FILE="${CHECKPOINT_FILE}.hits"
LEDGER_FILE="results/coverage_ledger.csv"

# Auto-detect checkpoint state for informative banner
RESTART_REQUESTED=""
for arg in "$@"; do
    if [ "$arg" = "--restart" ]; then RESTART_REQUESTED="yes"; fi
done

if [ -f "$CHECKPOINT_FILE" ]; then
    if [ -n "$RESTART_REQUESTED" ]; then
        echo "[wrapper] Found existing checkpoint, but --restart requested:"
        echo "          $CHECKPOINT_FILE will be DELETED on start."
    else
        echo "[wrapper] Found existing checkpoint — will auto-resume:"
        echo "            last completed (C, z): $(cat "$CHECKPOINT_FILE")"
        if [ -f "$HITS_FILE" ]; then
            HITS_BYTES=$(stat -c%s "$HITS_FILE" 2>/dev/null || echo 0)
            HITS_COUNT=$((HITS_BYTES / 28))
            echo "            hits already saved: $HITS_COUNT  (${HITS_BYTES} bytes)"
        fi
        echo "          Pass --restart to discard and start fresh."
    fi
fi

echo "============================================================"
echo "beal_bigint long run"
echo "============================================================"
echo "  bound:         $BOUND"
echo "  expmin/expmax: $EXPMIN / $EXPMAX"
echo "  extra flags:   $@"
echo "  result file:   $RESULT_FILE"
echo "  log file:      $LOG_FILE"
echo "  checkpoint:    $CHECKPOINT_FILE"
echo "  hits file:     $HITS_FILE  (incremental, M7)"
echo "  ledger:        $LEDGER_FILE"
echo
echo "  Stop cleanly:  pkill -INT beal_bigint"
echo "  Resume:        re-run the same command (auto-resume is default)"
echo "  Restart:       add --restart to discard checkpoint"
echo "============================================================"
echo

# Use stdbuf for line-buffered output, tee to log
exec stdbuf -oL ./beal_bigint "$BOUND" "$EXPMIN" "$EXPMAX" \
    --raw --skip-gmp-verify \
    --result-file "$RESULT_FILE" \
    --checkpoint "$CHECKPOINT_FILE" \
    --ledger "$LEDGER_FILE" \
    "$@" \
    2>&1 | stdbuf -oL tee "$LOG_FILE"
