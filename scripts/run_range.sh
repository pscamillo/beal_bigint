#!/bin/bash
# run_range.sh — wrapper around beal_bigint with checkpointing/ledger
#
# Usage:
#   ./scripts/run_range.sh <bound> <expmin> <expmax> [options]
#
# Options forwarded to binary:
#   --raw                 RAW mode (default V1-compat)
#   --c-min N             override C range start
#   --c-max N             override C range end
#   --skip-gmp-verify     bypass GMP verify (recommended for production runs)
#   --gmp-sample N        verify 1 in N hits (always verify coprimes)
#   --notes "TEXT"        notes column in ledger
#   --force               re-run even if range already in ledger

set -e

if [ $# -lt 3 ]; then
    echo "Usage: $0 <bound> <expmin> <expmax> [options]"
    exit 1
fi

BOUND=$1
EXPMIN=$2
EXPMAX=$3
shift 3

# Parse forward args
EXTRA_ARGS=()
MODE="v1compat"
VERIFY="full"
FORCE=0
NOTES=""
C_MIN=""
C_MAX=""

while [ $# -gt 0 ]; do
    case "$1" in
        --raw)              MODE="raw"; EXTRA_ARGS+=("--raw"); shift ;;
        --c-min)            C_MIN=$2; EXTRA_ARGS+=("--c-min" "$2"); shift 2 ;;
        --c-max)            C_MAX=$2; EXTRA_ARGS+=("--c-max" "$2"); shift 2 ;;
        --skip-gmp-verify)  VERIFY="skip-gmp"; EXTRA_ARGS+=("--skip-gmp-verify"); shift ;;
        --gmp-sample)       VERIFY="sample-1in$2"; EXTRA_ARGS+=("--gmp-sample" "$2"); shift 2 ;;
        --notes)            NOTES="$2"; EXTRA_ARGS+=("--notes" "$2"); shift 2 ;;
        --force)            FORCE=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LEDGER="$PROJECT_DIR/results/coverage_ledger.csv"
CHECKPOINT="$PROJECT_DIR/results/.checkpoint_${BOUND}_${EXPMIN}-${EXPMAX}_${MODE}.txt"
mkdir -p "$PROJECT_DIR/results"

# Result file naming (compatible with V1/V2.2 conventions)
C_LABEL=""
if [ -n "$C_MIN" ] || [ -n "$C_MAX" ]; then
    C_LABEL="_C${C_MIN:-2}-${C_MAX:-$BOUND}"
fi
OUTPUT_FILE="$PROJECT_DIR/results/frenteB_b${BOUND}_e${EXPMIN}-${EXPMAX}${C_LABEL}_${MODE}.txt"

# Check if range already done
if [ "$FORCE" != "1" ] && [ -f "$LEDGER" ]; then
    if python3 "$SCRIPT_DIR/coverage_ledger.py" check "$BOUND" "$EXPMIN" "$EXPMAX" "$MODE" 2>/dev/null; then
        echo "[run_range] Range already in ledger. Use --force to re-run."
        exit 0
    fi
fi

# Resume detection
RESUME_ARG=""
if [ -f "$CHECKPOINT" ]; then
    LAST=$(cat "$CHECKPOINT")
    echo "[run_range] Found checkpoint: last completed (C, z) = $LAST"
    echo "[run_range] Will resume from there."
    RESUME_ARG="--resume"
fi

cd "$PROJECT_DIR"
echo "[run_range] Starting:  ./beal_bigint $BOUND $EXPMIN $EXPMAX ${EXTRA_ARGS[@]}"
echo "[run_range] Output:    $OUTPUT_FILE"
echo "[run_range] Ledger:    $LEDGER"
echo "[run_range] Checkpt:   $CHECKPOINT"
echo "[run_range] Started:   $(date)"
echo

{ time ./beal_bigint "$BOUND" "$EXPMIN" "$EXPMAX" \
    --ledger "$LEDGER" \
    --checkpoint "$CHECKPOINT" \
    --result-file "$OUTPUT_FILE" \
    $RESUME_ARG \
    "${EXTRA_ARGS[@]}" 2>&1; } 2>&1 | tee "$OUTPUT_FILE"

EXIT_CODE=${PIPESTATUS[0]}

if [ "$EXIT_CODE" != "0" ]; then
    echo
    echo "[run_range] ERROR: beal_bigint exited with code $EXIT_CODE"
    echo "[run_range] Checkpoint preserved at $CHECKPOINT — re-run to resume."
    exit "$EXIT_CODE"
fi

echo
echo "[run_range] Completed: $(date)"

# Counter-example detection
COPRIME=$(grep -oP "coprime hits.*:\s+\K\d+" "$OUTPUT_FILE" | head -1 || echo "0")
if [ "$COPRIME" != "0" ]; then
    echo
    echo "==================================================================="
    echo "  ALERT: COPRIME HITS = $COPRIME — POTENTIAL COUNTEREXAMPLE!"
    echo "  Range: bound=$BOUND, exp=[$EXPMIN,$EXPMAX], mode=$MODE"
    echo "  Output: $OUTPUT_FILE"
    echo "  VERIFY MANUALLY BEFORE CELEBRATING."
    echo "==================================================================="
fi

echo "[run_range] Done."
