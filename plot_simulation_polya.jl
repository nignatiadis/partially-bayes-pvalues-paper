# Code to plot posterior Polya trees from some of the Monte Carlo replicates.


using Pkg
Pkg.activate(".")

using MultipleTesting
using EmpirikosBNP
using Empirikos
using Distributions
using HypothesisTests
using StatsBase
using Random
using JLD2
using Plots
using Test
using LaTeXStrings
pgfplotsx()

dir = @__DIR__

variance_distributions = (
    Dirac = Dirac(1.0),
    Uniform = Uniform(0.5, 2.0)
)

subbotin_parameters = (1.0, 1.5, 2.0, 2.5, 3.0)

seeds = 1:100

key_combinations = collect(Iterators.product(variance_distributions, subbotin_parameters, seeds))



#dirac_var_idx = [1, 3, 5, 7, 9]
#uniform_var_idx = [2, 4, 6, 8, 10]
dirac_var_idx = [1, 5, 9]
uniform_var_idx = [2, 6, 10]
transf = identity

for (idx_key, idx_set) in enumerate((dirac_var_idx, uniform_var_idx))
plots_list = []
for (idx, key_idx) in enumerate(idx_set)
    variance_dbn, subbotin_param, seed = key_combinations[key_idx]
    true_dbn = PGeneralizedGaussian(0, 1, subbotin_param) / std(PGeneralizedGaussian(0, 1, subbotin_param))
    
    μs = -4:0.01:4
    if isempty(ARGS)
        samples = load(joinpath(dir, "method_res_$(key_idx)_tree.jld2"), "neal_polya_samples")
        densities = Matrix{Float64}(undef, length(μs), length(samples.realized_pts))
        for (j, tree) in enumerate(samples.realized_pts)
            densities[:, j] = pdf(tree, μs)
        end
        lower_q = transf.([quantile(row, 0.005) for row in eachrow(densities)])
        upper_q = transf.([quantile(row, 0.995) for row in eachrow(densities)])
        final_density = densities[:, end]
    else
        bands = load(joinpath(only(ARGS), "method_res_$(key_idx).jld2"), "tree_bands")
        @assert μs == bands.grid
        lower_q, upper_q = transf.(bands.lower), transf.(bands.upper)
        final_density = bands.final
    end
    
    if idx == 1
        myplot = plot(μs, transf.(pdf(true_dbn, μs)), 
             label="Truth", 
             lw=1.3, 
             color=:darkblue,
             alpha = 0.9,
             linestyle=:solid,
             title=L"\xi = %$(subbotin_param)",
             grid = true,
             gridalpha = 0.3,
             gridstyle = :dot,
             framestyle = :box,
             legend=:topright,
             xlabel=L"z",
             ylabel=L"w(z)",
             ylim = transf.((0,0.8))
             )  
    else
        myplot = plot(μs, transf.(pdf(true_dbn, μs)), 
             label=false,
             lw=1.3, 
             color=:darkblue,
             alpha = 0.9,
             title=L"\xi = %$(subbotin_param)",
             grid = true,
             gridalpha = 0.3,
             gridstyle = :dot,
             framestyle = :box,
             legend=false,
             xlabel=L"z",
             ylabel="",
             ylim = transf.((0,0.8))
             )
    end
    
    if idx == 1
        plot!(myplot, μs, lower_q, 
              fillrange=upper_q,
              fillalpha=0.55,
              linealpha=0,
              color=:gray,
              label="99% CI")
    else
        plot!(myplot, μs, lower_q, 
              fillrange=upper_q,
              fillalpha=0.55,
              linealpha=0,
              lw=0,
              color=:gray,
              label=false)
    end
    
    if idx == 1
        plot!(myplot, μs, transf.(final_density),
              lw=1, 
              color=:green,
              alpha=0.6,
              label="Post.")
    else
        plot!(myplot, μs, transf.(final_density),
              lw=1, 
              color=:green,
              alpha=0.6,
              label=false)
    end
    
    push!(plots_list, myplot)
end

combined_plot = plot(plots_list..., 
                     layout=(1, 3), 
                     size=(850, 250),
                     left_margin=0Plots.mm,
                     right_margin=-1Plots.mm,
                     bottom_margin=3Plots.mm,
                     top_margin=2Plots.mm,
                     spacing=0Plots.mm)

combined_plot

savefig(combined_plot, joinpath(isempty(ARGS) ? pwd() : only(ARGS), "posterior_polya_trees_$(idx_key).pdf"))
end




