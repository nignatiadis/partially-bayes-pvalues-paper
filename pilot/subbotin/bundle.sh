#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
test -s pilot/subbotin/cache/seed_1.jld2
tar -czf pilot/subbotin/subbotin_pilot_bundle.tar.gz \
    Project.toml Manifest.toml SENS/SENS_standalone.R \
    pilot/subbotin/*.jl pilot/subbotin/*.R pilot/subbotin/*.sh \
    pilot/subbotin/*.sbatch pilot/subbotin/README.md pilot/subbotin/cache/seed_1.jld2
printf '%s\n' "$ROOT/pilot/subbotin/subbotin_pilot_bundle.tar.gz"
