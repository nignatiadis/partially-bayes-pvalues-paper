#!/bin/bash
# From data_applications/palmieri: bash submit_rb.sh CHAIN_DIRECTORY
# Use every other saved draw, i.e., every 100th sweep, for the 400 selected genes.
set -eu
dir=$1
for chain in 1 2 3 4; do
    test -f "$dir/chain_$chain/polya/draws_1000000.jld2" || { echo "Check chain $chain in $dir"; exit 1; }
done
parts=$(mktemp -d "$dir/rb_parts_XXXXXX")
export OPENBLAS_NUM_THREADS=1
resources=(--account=pi-ignat --partition=caslake --mem=6G --time=02:00:00)
cmd="${JULIA_BIN:-julia} --project=$dir/chain_1/env --threads=1 rb_chains.jl $dir 400 2 0 $parts"
job=$(sbatch --parsable "${resources[@]}" --array=1-40 --job-name=palmieri-rb \
    --output="$parts/%a.log" --wrap="$cmd \$SLURM_ARRAY_TASK_ID")
echo "Palmieri p-value array $job, logs in $parts"
sbatch "${resources[@]}" --dependency="afterok:$job" --job-name=rb-combine \
    --output=rb-%j.log --wrap="$cmd combine"
