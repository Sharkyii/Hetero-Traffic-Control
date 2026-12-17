#!/bin/bash
# Runs on the VM (from launch_signal_study.sh). The real-signal study, in order:
#   tests -> real greens from the video -> calibration in the main simulator -> Result 1 drift at
#   1-10 s -> Result 2 green search, with the benchmark rerun (v2 data, calibrated profile) in
#   parallel with the green search. Output: ~/htc/$OUT, with SHA256SUMS.
set -u
export SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1
cd ~/htc
PY=~/venv/bin/python
OUT=${OUT:-results/gcp_run_2026-12-17}
NCPU=$(nproc)
mkdir -p "$OUT/logs"
step() { echo "== $1 $(date -u +%FT%TZ)"; }

step START
step TESTS;        $PY -m pytest -q tests > "$OUT/logs/tests.log" 2>&1; echo "tests exit $?"
step REAL_SIGNAL;  $PY experiments/real_signal_timings.py --out "$OUT/real_signal" > "$OUT/logs/real_signal.log" 2>&1; echo "exit $?"
step CALIBRATION
$PY experiments/calibrate_main_sim.py --out "$OUT/calibration" \
    --start-profile calibration/profiles/segment_fit_2026-12-16.json \
    --workers "$NCPU" --lam "$NCPU" --generations 6 > "$OUT/logs/calibration.log" 2>&1
echo "exit $?"
PROFILE="$OUT/calibration/calibrated_profile.json"
step DRIFT
$PY experiments/drift_study.py --calibrated "$PROFILE" --windows "$OUT/calibration/windows.json" \
    --workers "$NCPU" --out "$OUT/drift" > "$OUT/logs/drift.log" 2>&1
echo "exit $?"
step GREEN_SEARCH_AND_BENCHMARK
$PY experiments/run_monte_carlo.py --profile "$PROFILE" --workers 4 --out-dir "$OUT/benchmark" \
    > "$OUT/logs/benchmark.log" 2>&1 &
BENCH=$!
$PY experiments/green_search.py --profile "$PROFILE" --real-signal "$OUT/real_signal" \
    --workers $((NCPU - 4)) --out "$OUT/green_search" > "$OUT/logs/green_search.log" 2>&1
echo "green search exit $?"
wait $BENCH; echo "benchmark exit $?"
step CHECKSUMS
(cd "$OUT" && find . -type f ! -name SHA256SUMS ! -path ./logs/run_all.log -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
step "ALL DONE"
