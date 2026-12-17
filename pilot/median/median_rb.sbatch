#!/bin/bash
# One task per chain and per 100,000 sweeps after burn-in.
# sbatch --array=0-19 pilot/median/median_rb.sbatch /path/to/simulation_results_chains/median 600000
#SBATCH --job-name=median-rb
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=10000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"${JULIA_BIN:-julia}" --project=. --threads=1 pilot/median/median_rb.jl "$1" "$2" "$SLURM_ARRAY_TASK_ID"
