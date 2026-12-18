#!/bin/bash
# From data_applications/palmieri: bash submit_figures.sh CHAIN_DIRECTORY [RB_JOB_ID]
set -eu
export PALMIERI_DIR=$1 OPENBLAS_NUM_THREADS=1
test -f "$PALMIERI_DIR/chain_4/design.jld2" || { echo "Check chain directory: $PALMIERI_DIR"; exit 1; }
export_args=(--job-name=palmieri-export)
if [[ ! -s "$PALMIERI_DIR/rb_chains.jld2" ]]; then
    export_args+=(--dependency="afterok:${2:?Please supply the rb_chains.jl job ID}")
fi

# Fig. 5a uses all saved draws and can run while rb_chains.jl is in progress.
job=$(sbatch --parsable --cpus-per-task=8 boundary.sbatch all)
echo "Pólya boundary array $job"
sbatch --dependency="afterok:$job" --array=0 --time=01:00:00 boundary.sbatch all

resources=(--account=pi-ignat --partition=caslake --mem=8G --time=04:00:00)
julia="${JULIA_BIN:-julia} --project=$PALMIERI_DIR/chain_1/env --threads=1"
sbatch "${resources[@]}" --job-name=normal-boundary --wrap="$julia boundary.jl normal"
sbatch "${resources[@]}" "${export_args[@]}" --wrap="$julia export_figures.jl"
