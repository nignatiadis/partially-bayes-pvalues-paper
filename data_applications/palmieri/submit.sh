#!/bin/bash
# Run from the repository root. Add --flip for Supplement J.2.
set -eu
case "$*" in
    "")     dir=runs/palmieri ;;
    --flip) dir=runs/palmieri_flip ;;
    *) echo "Usage: bash data_applications/palmieri/submit.sh [--flip]"; exit 1 ;;
esac
mkdir -p "$dir" results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
opts=(--account=pi-ignat --partition=caslake --mem=8G --output="$dir/%x_%A_%a.log")
julia="julia --project=. --threads=1 data_applications/palmieri"
chain="$julia/run_chains.jl \$SLURM_ARRAY_TASK_ID"

# Split each chain across two allocations to stay within the 28-hour limit.
first=$(sbatch --parsable "${opts[@]}" --job-name=chains --time=28:00:00 --array=1-4 \
    --wrap="$chain 500000 $*")
last=$(sbatch --parsable "${opts[@]}" --job-name=chains --time=28:00:00 --array=1-4 \
    --dependency="aftercorr:$first" --wrap="$chain 1000000 $*")
echo "$dir chain arrays $first and $last"

# Ten jobs per chain for the integrated p-values and rejection boundaries.
opts+=(--time=04:00:00)
pvals=$(sbatch --parsable "${opts[@]}" --job-name=pvalues --array=1-40 --dependency="afterok:$last" \
    --wrap="$julia/pvalues.jl $dir \$SLURM_ARRAY_TASK_ID")
if [[ $dir == runs/palmieri ]]; then
    sbatch "${opts[@]}" --job-name=diagnostics --dependency="afterok:$last" --wrap="$julia/diagnostics.jl"
    normal=$(sbatch --parsable "${opts[@]}" --job-name=normal --dependency="afterok:$last" \
        --wrap="$julia/boundary.jl normal")
    parts=$(sbatch --parsable "${opts[@]}" --job-name=boundary --array=1-40 --cpus-per-task=4 \
        --dependency="afterok:$last" --wrap="julia --project=. --threads=4 --heap-size-hint=4G data_applications/palmieri/boundary.jl \$SLURM_ARRAY_TASK_ID")
    polya=$(sbatch --parsable "${opts[@]}" --job-name=pool --dependency="afterok:$parts" \
        --wrap="$julia/boundary.jl combine")
    pvals="$pvals:$normal:$polya"
fi
sbatch "${opts[@]}" --job-name=summary --dependency="afterok:$pvals" --wrap="$julia/pvalues.jl $dir combine"
