#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
if type module >/dev/null 2>&1; then
    module load "${PILOT_R_MODULE:-R/4.4.1}"
fi
export LC_ALL=C
PILOT=${PILOT_OUTPUT:-$ROOT/pilot/subbotin/results}
OUTPUT=${STUDY_OUTPUT:-$ROOT/pilot/full_study/results}
mkdir -p "$OUTPUT" "$ROOT/pilot/full_study/logs"
OUTPUT=$(cd "$OUTPUT" && pwd)
JULIA=${JULIA_BIN:-julia}
"$JULIA" --project="$ROOT" --startup-file=no --threads=1 pilot/subbotin/preflight.jl
"$JULIA" --project="$ROOT" --startup-file=no --threads=1 pilot/full_study/prepare.jl "$PILOT" "$OUTPUT"
TASKS=$(<"$OUTPUT/remaining_tasks.txt")
if [[ -z "$TASKS" ]]; then
    printf 'All 1000 tasks already complete; aggregating without resampling.\n'
    "$JULIA" --project="$ROOT" --startup-file=no --threads=1 pilot/full_study/aggregate.jl "$OUTPUT"
    exit 0
fi
JOB=$(sbatch --parsable --array="$TASKS" \
    --output="$ROOT/pilot/full_study/logs/study-%A_%a.log" "$@" \
    "$ROOT/pilot/full_study/study.sbatch" "$ROOT" "$OUTPUT")
JOB=${JOB%%;*}
printf 'Study array submitted: %s\n' "$JOB"
SUMMARY=$(sbatch --parsable --dependency="afterok:$JOB" \
    --output="$ROOT/pilot/full_study/logs/summary-%j.log" "$@" \
    "$ROOT/pilot/full_study/aggregate.sbatch" "$ROOT" "$OUTPUT")
printf 'Summary job: %s\nResults: %s\n' "$SUMMARY" "$OUTPUT"
