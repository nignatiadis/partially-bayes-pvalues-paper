#!/bin/bash
#SBATCH --job-name=subbotin-summary
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -euo pipefail
ROOT=$1
OUTPUT=$2
cd "$ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 LC_ALL=C
"${JULIA_BIN:-julia}" --project="$ROOT" --startup-file=no --threads=1 \
    pilot/subbotin/aggregate.jl "$OUTPUT"
