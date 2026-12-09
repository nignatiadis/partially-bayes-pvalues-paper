#!/bin/bash

#SBATCH --job-name=compound
#SBATCH --array=1-1000
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=10000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -eu
module load R/4.4.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C

# Execute the Julia script, passing the SLURM_ARRAY_TASK_ID as an argument
"${JULIA_BIN:-julia}" --project=. --threads=1 simulation.jl "$SLURM_ARRAY_TASK_ID"
