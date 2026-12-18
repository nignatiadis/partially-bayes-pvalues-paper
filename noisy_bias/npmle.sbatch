#!/bin/bash
# Refit the NPMLE of finished noisy-bias tasks with the current grid. Submit from the repository root:
#   sbatch noisy_bias/npmle.sbatch

#SBATCH --job-name=noisy_bias_npmle
#SBATCH --array=1-500
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=16000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"${JULIA_BIN:-julia}" --project=. --threads=1 noisy_bias/npmle.jl "$SLURM_ARRAY_TASK_ID"
