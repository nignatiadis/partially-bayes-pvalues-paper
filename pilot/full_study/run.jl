include("../subbotin/run.jl")
include("design.jl")

function run_task(task, output; kwargs...)
    run_pilot(task_protocol(task; kwargs...), scenario_dir(output, mod1(task, 10));
        cache = laptop_cache(task))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("Usage: run.jl TASK_ID OUTPUT_DIR")
    run_task(parse(Int, ARGS[1]), abspath(ARGS[2]))
end
