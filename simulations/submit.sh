#!/bin/bash
# From the repository root, e.g. bash simulations/submit.sh location
set -eu
study=$1
case "$study" in
    location) tasks=1-358,360-989,991-1000; script="location.jl location" ;;
    median)   tasks=1-100; script="location.jl median" ;;
    bias)     tasks=1-400; script="bias.jl" ;;
    *) echo "Choose location, median or bias"; exit 1 ;;
esac

mkdir -p runs/"$study" results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
opts=(--account=pi-ignat --partition=caslake --mem=16G --output="runs/$study/%A_%a.log")
job=$(sbatch --parsable "${opts[@]}" --job-name="$study" --array="$tasks" --time=24:00:00 \
    --wrap="julia --project=. --threads=1 simulations/$script \$SLURM_ARRAY_TASK_ID")
echo "$study array $job"
sbatch "${opts[@]}" --job-name="$study-summary" --dependency="afterok:$job" --time=01:00:00 \
    --wrap="julia --project=. simulations/summarize.jl $study"
