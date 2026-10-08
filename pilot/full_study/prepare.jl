include("../subbotin/common.jl")
include("design.jl")
include("planning.jl")

length(ARGS) == 2 || error("Usage: prepare.jl PILOT_RESULTS FULL_RESULTS")
prepare_study(abspath(ARGS[1]), abspath(ARGS[2]))
