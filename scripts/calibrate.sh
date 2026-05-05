#!/bin/bash
# calibrate.sh — small calibration matrix for Phase 1 v0
#
# Goal:
#   1. Confirm 0 FPs across multiple regimes (validates skip-gmp safety)
#   2. Measure wall time per regime (calibrate matrix for overnight runs)
#   3. Compare GMP-full vs GMP-skip on same range (must produce same hit count)
#
# Runs ~6 short batches; total ~5-15 min depending on GPU load.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

BIN=./beal_bigint
if [ ! -x "$BIN" ]; then
    echo "Build first: make ARCH=sm_120"
    exit 1
fi

CALIB_DIR="results/calibration"
mkdir -p "$CALIB_DIR"
LEDGER_BACKUP="results/coverage_ledger.csv.before-calibration"
[ -f results/coverage_ledger.csv ] && cp results/coverage_ledger.csv "$LEDGER_BACKUP"

echo "=========================================================="
echo "Frente B Phase 1 v0 — Calibration Matrix"
echo "=========================================================="
echo "Backup ledger: $LEDGER_BACKUP"
echo

run_pair() {
    local bound=$1
    local emin=$2
    local emax=$3
    local mode_flag=$4    # --raw or empty
    local label=$5

    local out_full="$CALIB_DIR/${label}_full.txt"
    local out_skip="$CALIB_DIR/${label}_skip.txt"

    echo "----- $label : bound=$bound exp=$emin-$emax $mode_flag -----"
    echo ">>> GMP full"
    $BIN "$bound" "$emin" "$emax" $mode_flag 2>&1 | tee "$out_full" | grep -E "candidates|confirmed|false|coprime|wall"
    echo
    echo ">>> GMP skip"
    $BIN "$bound" "$emin" "$emax" $mode_flag --skip-gmp-verify 2>&1 | tee "$out_skip" | grep -E "candidates|confirmed|false|coprime|wall"
    echo

    # Compare hit lists
    grep "^  [0-9]" "$out_full" | sort > "${out_full}.hits"
    grep "^  [0-9]" "$out_skip" | sort > "${out_skip}.hits"
    if diff -q "${out_full}.hits" "${out_skip}.hits" >/dev/null; then
        echo "  ✓ Hit lists IDENTICAL between full and skip"
    else
        local nfull=$(wc -l < "${out_full}.hits")
        local nskip=$(wc -l < "${out_skip}.hits")
        echo "  ⚠ DIFFERENT: full=$nfull skip=$nskip lines"
        echo "  See diff: diff ${out_full}.hits ${out_skip}.hits"
    fi
    echo
}

# ----- V1-compat sanity (must produce 17/50) -----
run_pair  50 3  6 ""     "v1c_b50_e3-6"
run_pair 100 3 10 ""     "v1c_b100_e3-10"

# ----- RAW small (Phase 1 territory) -----
run_pair  50 3  6 "--raw"  "raw_b50_e3-6"
run_pair 100 3 10 "--raw"  "raw_b100_e3-10"

# ----- RAW medium (production preview) -----
run_pair 500 3 10 "--raw"  "raw_b500_e3-10"
run_pair 100 3 15 "--raw"  "raw_b100_e3-15"

echo "=========================================================="
echo "Calibration done. Summary in:"
echo "  results/coverage_ledger.csv"
echo "  $CALIB_DIR/*"
echo
echo "Action items:"
echo "  1. Look at ALL '✓ Hit lists IDENTICAL' lines above."
echo "  2. If any 'DIFFERENT' line appears, --skip-gmp-verify is UNSAFE for that regime."
echo "  3. If all identical, run production with --skip-gmp-verify for max throughput."
echo "  4. Wall times in ledger guide overnight matrix planning."
echo "=========================================================="
