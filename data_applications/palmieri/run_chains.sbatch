#!/bin/bash
# Submit from data_applications/palmieri. Resubmitting resumes each chain;
# RETAINED=500000 sbatch run_chains.sbatch extends them; FLIP=1 runs the sign-flipped data.

#SBATCH --job-name=palmieri-normal-start
#SBATCH --array=1-4
#SBATCH --time=28:00:00
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=8000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake
#SBATCH --output=chains_%A_%a.log

set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C

# Only one writer per chain, including after a timeout.
folder="output/chains_202612${FLIP:+_flip}/chain_$SLURM_ARRAY_TASK_ID"
mkdir -p "$folder"
exec 9>"$folder/run.lock"
flock -n 9
rm -f "$folder/run.pid"
"${JULIA_BIN:-julia}" --threads=1 run_chains.jl "$SLURM_ARRAY_TASK_ID" "${RETAINED:-200000}" ${FLIP:+--flip}
