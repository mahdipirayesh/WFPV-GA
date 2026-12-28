#!/usr/bin/env bash
# Full reproduction, about 25 min on 8 cores:
#   data preparation -> PPG-DaLiA CV tuning -> per-window runs -> tables -> extended results -> paper -> verification
# Environment: TUNE=0 reuses the committed results/tuning_dalia instead of re-running the 36-setting grid;
#              WORKERS sets the number of processes (default: all CPUs); PYTHON selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
W=${WORKERS:-$(nproc)}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # parallelism comes from processes
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1797379200}          # fixed PDF dates: a re-run leaves the PDFs unchanged
$PY scripts/prepare_data.py all --workers "$W"
if [ "${TUNE:-1}" = 1 ]; then
  $PY scripts/tune_dalia.py --workers "$W"
fi
for d in dalia ieee galaxy; do
  $PY scripts/run_benchmarks.py "$d" --workers "$W"
done
$PY scripts/dalia_e4_native.py          # PPG-DaLiA: head-to-head with the Empatica E4's own HR
$PY scripts/analyze.py
$PY scripts/group_tables.py
$PY scripts/timing.py
$PY scripts/extended_results.py          # results/extended: T1-T12, S1, F1-F5, headline_numbers.json
$PY scripts/paper_results.py             # results/paper: the arXiv paper's Fig. 2-5, Tables I-IV, paper_numbers.json
$PY scripts/verify.py
gzip -kfn results/windows_*.csv          # the compressed copies are the ones committed to the repository
