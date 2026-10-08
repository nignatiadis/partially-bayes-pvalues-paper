include("../subbotin/export_cache.jl")
for task in (2, 6)
    export_cache(task, joinpath(@__DIR__, "cache/task_$task.jld2"))
end
