# Match simulation.jl: variance changes fastest, then noise shape, then seed.
function task_protocol(task; kwargs...)
    1 <= task <= 1000 || error("Original study task IDs are 1:1000")
    protocol(cld(task, 10); scenario = mod1(task, 10), kwargs...)
end

scenario_dir(output, scenario) = joinpath(output, "scenario_$scenario")
result_path(output, task) = joinpath(scenario_dir(output, mod1(task, 10)), "method_res_$task.jld2")
laptop_cache(task) = task == 10 ? CACHE : task in (2, 6) ? joinpath(@__DIR__, "cache/task_$task.jld2") : nothing
