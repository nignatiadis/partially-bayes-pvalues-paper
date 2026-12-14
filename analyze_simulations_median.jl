using Pkg
Pkg.activate(".")
using JLD2
using Plots
pgfplotsx()
using LaTeXStrings
using DataFrames 
using CSV
using Statistics
using Distributions


dbn_uncentered = Exponential(1.0) 
dbn = dbn_uncentered - median(dbn_uncentered)






function load_and_aggregate(results_dir::String; task_ids=1:100)
    rows = []

    for task_id in task_ids
        file_path = joinpath(results_dir, "method_res_$(task_id).jld2")
        isfile(file_path) || (@warn "Missing: $file_path"; continue)
        data = load(file_path)

        for (method_name, r) in pairs(data["results"])
            push!(rows, (
                method = string(method_name),
                Uniformity_Pval = hasproperty(r, :Uniformity_Pval) ? r.Uniformity_Pval : missing,
                Power_Pval = hasproperty(r, :Power_Pval) ? r.Power_Pval : missing,
                FDP_BH = r.FDP_BH,
                Power_BH = r.Power_BH,
                discoveries_BH = r.discoveries_BH,
            ))
        end
    end

    df = DataFrame(rows)
    metrics = [:Uniformity_Pval, :Power_Pval, :FDP_BH, :Power_BH, :discoveries_BH]

    DataFrames.combine(groupby(df, :method),
        [m => mean => m for m in metrics]...,
        nrow => :n_seeds
    )
end

dir = @__DIR__
# Results folder of simulation_median.jl as the argument; without one, the old results.
results_dir = isempty(ARGS) ? joinpath(dir, "simulation_results", "median") : only(ARGS)
results = load_and_aggregate(results_dir)
CSV.write(joinpath(results_dir, "aggregated_results.csv"), results)













# Plotting

transf = identity

μs = -2:0.01:5
if isempty(ARGS)
    neal_polya_samples = load(joinpath(results_dir, "method_res_1_tree.jld2"), "neal_polya_samples")
    @show n_mc = length(neal_polya_samples.realized_pts)
    densities = zeros(length(μs), n_mc)
    for j in Base.OneTo(n_mc)
        pt_sample = neal_polya_samples.realized_pts[j]
        densities[:, j] = pdf(pt_sample, μs)
    end
    lower_q = transf.([quantile(densities[i, :], 0.005) for i in 1:length(μs)])
    upper_q = transf.([quantile(densities[i, :], 0.995) for i in 1:length(μs)])
    final_density = densities[:, end]
else
    bands = load(joinpath(results_dir, "method_res_1.jld2"), "tree_bands")
    @assert μs == bands.grid
    lower_q, upper_q = transf.(bands.lower), transf.(bands.upper)
    final_density = bands.final
end
    
    
myplot = plot(μs, transf.(pdf(dbn, μs)), 
             label="Truth", 
             lw=1.3, 
             color=:darkblue,
             alpha = 0.9,
             linestyle=:solid,
             grid = true,
             gridalpha = 0.3,
             gridstyle = :dot,
             framestyle = :box,
             legend=:topright,
             xlabel=L"z",
             ylabel=L"w(z)",
             ylim = transf.((0,1.2))
             )  

 plot!(myplot, μs, lower_q, 
              fillrange=upper_q,
              fillalpha=0.55,
              linealpha=0,
              color=:gray,
              label="99% CI")

plot!(myplot, μs, transf.(final_density), 
              lw=1, 
              color=:green,
              alpha=0.6,
              label="Post.")

savefig(myplot, "polya_density_exponential.pdf")