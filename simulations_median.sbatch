#!/bin/bash

#SBATCH --job-name=compound_median
#SBATCH --array=1-100
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=10000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C

# Execute the Julia script, passing the SLURM_ARRAY_TASK_ID as an argument
"${JULIA_BIN:-julia}" --project=. --threads=1 simulation_median.jl "$SLURM_ARRAY_TASK_ID"
