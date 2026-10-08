include("common.jl")

function aggregate(output; seeds = 1:50, scenario = 10)
    task_id(seed) = protocol(seed; scenario).task_id
    missing_seeds = [s for s in seeds if !isfile(joinpath(output, "method_res_$(task_id(s)).jld2"))]
    isempty(missing_seeds) || error("Incomplete pilot; missing seeds $missing_seeds. Not averaging successful jobs only.")
    rows = NamedTuple[]
    for seed in seeds
        saved = load(joinpath(output, "method_res_$(task_id(seed)).jld2"))
        @assert saved["protocol"] == protocol(seed; scenario)
        @assert keys(saved["results"]) == METHODS
        alternative = saved["alternative"]
        for method in METHODS
            m = getproperty(saved["results"], method)
            rule = method in (:sens_general, :sens_gaussian) ? "SENS" : "BH"
            for (metric, value) in (("FDP", m.FDP_BH), ("power", m.Power_BH),
                ("rejections", m.discoveries_BH), ("false_discoveries", m.false_discoveries_BH))
                push!(rows, (; seed, task_id = task_id(seed), method = string(method), rule,
                    window = "all_100k", metric, value = Float64(value)))
            end
            if hasproperty(saved["pvalues"], method)
                pvalues = getproperty(saved["pvalues"], method)
                for threshold in THRESHOLDS
                    push!(rows, (; seed, task_id = task_id(seed), method = string(method), rule,
                        window = "all_100k", metric = "null_rate_$(threshold)",
                        value = mean(pvalues[.!alternative] .<= threshold)))
                end
            end
        end
        for method in (:neal2, :neal_polya), window in (:first, :last)
            pvalues = getproperty(saved["pb_windows"][method], window)
            m = pvalue_metrics(alternative, pvalues)
            for (metric, value) in (("FDP", m.FDP_BH), ("power", m.Power_BH),
                ("rejections", m.discoveries_BH), ("false_discoveries", m.false_discoveries_BH))
                push!(rows, (; seed, task_id = task_id(seed), method = string(method), rule = "BH",
                    window = "$(window)_50k", metric, value = Float64(value)))
            end
        end
    end
    CSV.write(joinpath(output, "per_replication.csv"), rows)
    table = DataFrame(rows)
    summaries = NamedTuple[]
    for group in groupby(table, [:method, :rule, :window, :metric])
        values = group.value
        @assert length(values) == length(seeds) && length(unique(group.seed)) == length(seeds)
        estimate = mean(values)
        mcse = std(values) / sqrt(length(values))
        halfwidth = quantile(TDist(length(values) - 1), 0.975) * mcse
        bounded = group.metric[1] in ("FDP", "power") || startswith(group.metric[1], "null_rate_")
        push!(summaries, (; method = group.method[1], rule = group.rule[1],
            window = group.window[1], metric = group.metric[1], replicates = length(values),
            estimate, mcse, lower_95 = max(0.0, estimate - halfwidth),
            upper_95 = bounded ? min(1.0, estimate + halfwidth) : estimate + halfwidth))
    end
    CSV.write(joinpath(output, "summary.csv"), summaries)
    for row in summaries
        row.window == "all_100k" && row.metric in ("FDP", "power", "rejections") && println(row)
    end
    println("FDR is mean per-replication FDP, not pooled false discoveries / pooled rejections.")
    println("MCSE and approximate 95% t intervals use variation across independent datasets.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    aggregate(isempty(ARGS) ? joinpath(@__DIR__, "results") : abspath(only(ARGS)))
end
