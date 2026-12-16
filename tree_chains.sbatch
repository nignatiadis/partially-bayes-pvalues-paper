#!/bin/bash
# sbatch tree_chains.sbatch gaussian   (or median)
# sbatch tree_chains.sbatch gaussian 2000000   extends each chain to two million sweeps
#SBATCH --job-name=tree-chains
#SBATCH --array=0-3
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=10000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
chain=$SLURM_ARRAY_TASK_ID
output="simulation_results_chains/$1/chain_$chain"
mkdir -p "$output"
flock -n "$output/run.lock" "${JULIA_BIN:-julia}" --project=. --threads=1 tree_chains.jl "$1" "$chain" "${2:-1000000}" "$output"
