#!/bin/bash
#SBATCH --job-name=subbotin-pilot
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -euo pipefail
ROOT=$1
OUTPUT=$2
cd "$ROOT"
if type module >/dev/null 2>&1; then
    module load "${PILOT_R_MODULE:-R/4.4.1}"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 LC_ALL=C
"${JULIA_BIN:-julia}" --project="$ROOT" --startup-file=no --threads=1 --heap-size-hint=4G \
    pilot/subbotin/run.jl "$SLURM_ARRAY_TASK_ID" "$OUTPUT"
