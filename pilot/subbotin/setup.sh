#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
if type module >/dev/null 2>&1; then
    module load "${PILOT_R_MODULE:-R/4.4.1}"
fi
export LC_ALL=C JULIA_NUM_PRECOMPILE_TASKS=1
JULIA=${JULIA_BIN:-julia}
"$JULIA" --startup-file=no -e 'VERSION == v"1.10.12" || error("Set JULIA_BIN to Julia 1.10.12")'
Rscript -e 'if (!requireNamespace("HDInterval", quietly=TRUE)) { lib <- path.expand(Sys.getenv("R_LIBS_USER")); dir.create(lib, recursive=TRUE, showWarnings=FALSE); .libPaths(c(lib, .libPaths())); install.packages("HDInterval", repos="https://cloud.r-project.org", lib=lib) }'
"$JULIA" --project="$ROOT" --startup-file=no -e 'using Pkg; Pkg.instantiate()'
"$JULIA" --project="$ROOT" --startup-file=no --threads=1 pilot/subbotin/preflight.jl
