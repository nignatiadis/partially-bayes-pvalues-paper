# Supplement J and the posterior intervals in Figure 7b.
using JLD2, CSV, DataFrames, StaticArrays, EmpirikosBNP, Distributions
include("chain_tools.jl")

dir = "runs/palmieri"
prior = load(joinpath(dir, "chain_1", "design.jld2"), "base_polya")
quantities = (:clusters, :logalpha, :mean_variance, :raw_tree_variance,
              :density_0, :density_1, :density_2)
traces = zeros(1_000_000, 4, length(quantities))
x = range(-4, 4, length=400)
densities = zeros(length(x), 80_000)  # four chains, every 50th sweep
for c in 1:4, b in 1000:1000:1_000_000
    file = joinpath(dir, "chain_$c", "polya", "draws_$b.jld2")
    trace, trees = load(file, "trace", "trees")
    @assert last(trace).iteration == b
    for (k, q) in enumerate(quantities)
        traces[b-999:b, c, k] .= getproperty.(trace, q)
    end
    for j in axes(trees.branches, 2)
        layers = [trees.branches[2^l-1:2^(l+1)-2, j] for l in 1:prior.J]
        tree = LocationScale(trees.locations[j], trees.scales[j], EmpirikosBNP.PolyaTree(prior, layers))
        col = (c-1)*20_000 + (b-1000)÷50 + j
        densities[:, col] = pdf(tree, x)
    end
end

summary_table = map(1:length(quantities)) do k
    chains = eachcol(traces[:, :, k])
    (; quantity=quantities[k], rhat=round(rhat(chains), digits=3), ESS=round(Int, sum(ess, chains)))
end
CSV.write("results/palmieri_diagnostics.csv", summary_table)
lower = [quantile(row, 0.005) for row in eachrow(densities)]
upper = [quantile(row, 0.995) for row in eachrow(densities)]
CSV.write("results/palmieri_density.csv",
          (; x=collect(x), lower, upper, final_draw=densities[:, end], normal=pdf.(Normal(), x)))
