#!/bin/bash
# From data_applications/palmieri:
# job=$(sbatch --parsable boundary.sbatch)
# sbatch --dependency=afterok:$job --array=0 --time=01:00:00 boundary.sbatch

#SBATCH --job-name=palmieri-boundary
#SBATCH --array=1-40
#SBATCH --time=24:00:00
#SBATCH --mem=8G
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake

set -eu
export OPENBLAS_NUM_THREADS=1
task=$SLURM_ARRAY_TASK_ID
if [ "$task" = 0 ]; then task=combine; fi
dir=${PALMIERI_DIR:-output/chains_202612}
"${JULIA_BIN:-julia}" --project="$dir/chain_1/env" --threads="${SLURM_CPUS_PER_TASK:-1}" \
    --heap-size-hint=4G boundary.jl "$task" "$@"
