#!/bin/bash
# Noisy-bias simulation: 5 values of γ × 100 seeds. Submit from the repository root:
#   sbatch noisy_bias/simulation.sbatch
#   sbatch --array=1-40 noisy_bias/simulation.sbatch signed  # first ten seeds

#SBATCH --job-name=noisy_bias
#SBATCH --array=1-500
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=16000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"${JULIA_BIN:-julia}" --project=. --threads=1 noisy_bias/simulation.jl "$SLURM_ARRAY_TASK_ID" "$@"
