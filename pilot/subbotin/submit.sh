#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
if type module >/dev/null 2>&1; then
    module load "${PILOT_R_MODULE:-R/4.4.1}"
fi
export LC_ALL=C
OUTPUT=${PILOT_OUTPUT:-$ROOT/pilot/subbotin/results}
mkdir -p "$OUTPUT" "$ROOT/pilot/subbotin/logs"
OUTPUT=$(cd "$OUTPUT" && pwd)
"${JULIA_BIN:-julia}" --project="$ROOT" --startup-file=no --threads=1 pilot/subbotin/preflight.jl
JOB=$(sbatch --parsable --array="1-50%${PILOT_CONCURRENCY:-10}" \
    --output="$ROOT/pilot/subbotin/logs/pilot-%A_%a.log" "$@" \
    "$ROOT/pilot/subbotin/pilot.sbatch" "$ROOT" "$OUTPUT")
JOB=${JOB%%;*}
printf 'Pilot array submitted: %s\n' "$JOB"
SUMMARY=$(sbatch --parsable --dependency="afterok:$JOB" \
    --output="$ROOT/pilot/subbotin/logs/summary-%j.log" "$@" \
    "$ROOT/pilot/subbotin/aggregate.sbatch" "$ROOT" "$OUTPUT")
printf 'Pilot array: %s\nSummary job: %s\nResults: %s\n' "$JOB" "$SUMMARY" "$OUTPUT"
