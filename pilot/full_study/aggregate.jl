include("../subbotin/aggregate.jl")
include("design.jl")

function aggregate_study(output; seeds = 1:100)
    missing_tasks = [10(seed - 1) + scenario for seed in seeds for scenario in 1:10
        if !isfile(result_path(output, 10(seed - 1) + scenario))]
    isempty(missing_tasks) || error("Incomplete study; missing tasks $missing_tasks")
    summaries, replications = DataFrame[], DataFrame[]
    for scenario in 1:10
        folder = scenario_dir(output, scenario)
        aggregate(folder; seeds, scenario)
        p = protocol(1; scenario)
        for (filename, tables) in (("summary.csv", summaries), ("per_replication.csv", replications))
            table = CSV.read(joinpath(folder, filename), DataFrame)
            insertcols!(table, 1, :scenario => scenario, :shape => p.shape,
                :variance => (isodd(scenario) ? "homoscedastic" : "heteroscedastic"))
            push!(tables, table)
        end
    end
    CSV.write(joinpath(output, "summary.csv"), vcat(summaries...))
    CSV.write(joinpath(output, "per_replication.csv"), vcat(replications...))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: aggregate.jl OUTPUT_DIR")
    aggregate_study(abspath(only(ARGS)))
end
