#!/bin/bash
# From data_applications/palmieri: bash submit_figures.sh CHAIN_DIRECTORY [RB_COMBINE_JOB_ID]
set -eu
export PALMIERI_DIR=$1 OPENBLAS_NUM_THREADS=1
test -f "$PALMIERI_DIR/chain_4/design.jld2" || { echo "Check chain directory: $PALMIERI_DIR"; exit 1; }
# Fig. 5a. Every tenth saved Pólya draw (every 500th sweep) and all Normal draws.
step=10
job=$(sbatch --parsable --cpus-per-task=4 --time=04:00:00 boundary.sbatch "$step")
echo "Pólya boundary array $job"
sbatch --dependency="afterok:$job" --array=0 --time=01:00:00 --output=boundary-%A.log boundary.sbatch "$step"

resources=(--account=pi-ignat --partition=caslake --mem=8G --time=04:00:00)
julia="${JULIA_BIN:-julia} --project=$PALMIERI_DIR/chain_1/env --threads=1"
sbatch "${resources[@]}" --job-name=normal-boundary --wrap="$julia boundary.jl normal"

# Only the figure export needs the integrated p-values.
if [[ -s "$PALMIERI_DIR/rb_chains.jld2" ]]; then
    sbatch "${resources[@]}" --job-name=palmieri-export --wrap="$julia export_figures.jl"
elif [[ -n ${2:-} ]]; then
    sbatch "${resources[@]}" --job-name=palmieri-export --dependency="afterok:$2" --wrap="$julia export_figures.jl"
else
    echo "Both boundaries submitted. Run export_figures.jl after the p-values are ready."
fi
