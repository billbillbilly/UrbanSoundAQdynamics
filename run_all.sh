#!/usr/bin/env bash
# Run the whole UrbanSoundAQdynamics pipeline, step by step, and stop at the first error.
#
#   bash run_all.sh                      # all 10 cities
#   bash run_all.sh manhattan boston     # only these cities
#   SMOKE_TEST=1 bash run_all.sh         # also run a 20-strata download test on Manhattan first
#   PYTHON=python3 bash run_all.sh       # another Python
#
# Every step resumes and skips finished work, so re-running after a stop is safe.
# A log of each run is written to data/logs/run_all_<date>.log.
set -eo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
if [ "$#" -gt 0 ]; then CITIES=(--cities "$@"); else CITIES=(); fi

mkdir -p data/logs
LOG="data/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "run_all.sh started $(date)  cities: ${*:-all}"

step() {
  echo
  echo "########## $* ($(date +%H:%M:%S)) ##########"
  "$PY" run_pipeline.py "$@"
}

step boundaries "${CITIES[@]}"     # city boundaries + land outlines
step enumerate  "${CITIES[@]}"     # ~2-3k vector tiles in total, cached
step buildings  "${CITIES[@]}"     # drop images inside building footprints (Overture, cached)
step sample     "${CITIES[@]}"     # prints a coverage table per city (also in the log)

if [ "${SMOKE_TEST:-0}" = "1" ]; then
  step download --cities manhattan --limit-strata 20   # smoke test
fi

step download   "${CITIES[@]}"
step streetlike "${CITIES[@]}"     # scores, refills rejected strata and scores again, up to 5 rounds
step predict    "${CITIES[@]}"
step export     "${CITIES[@]}"     # raw data per city -> data/raw/<city>/
step summarize  "${CITIES[@]}"
step plot       "${CITIES[@]}"     # paper Figures 1, 2, S1, S2 per city -> data/figures/<city>/

echo
echo "run_all.sh finished $(date)  log: $LOG"
