# Aggregate the noisy-bias simulation:  julia --project=. noisy_bias/analyze.jl
# Writes noisy_bias/aggregated_results.csv with means and standard errors over seeds.

using JLD2, CSV, DataFrames, Statistics, Distributions

dir = get(ENV, "NOISY_BIAS_OUTPUT", joinpath(@__DIR__, "results"))
files = filter(endswith(".jld2"), readdir(dir; join = true))

rows = NamedTuple[]
for f in files
    r = load(f)
    for (method, m) in r["results"]
        push!(rows, (; gamma = r["γ"], seed = r["seed"], method = String(method), m...))
    end
end
df = DataFrame(rows)

metrics = [:Uniformity_Pval, :Power_Pval, :FDP_BH, :Power_BH]
se(x) = std(x) / sqrt(length(x))
summary = combine(groupby(df, [:gamma, :method]), nrow => :n_seeds,
                  [m => mean => Symbol(m, :_mean) for m in metrics]...,
                  [m => se => Symbol(m, :_se) for m in metrics]...)
sort!(summary, [:method, :gamma])

CSV.write(joinpath(@__DIR__, "aggregated_results.csv"), summary)
show(summary[:, [:method, :gamma, :n_seeds, :Uniformity_Pval_mean, :Power_Pval_mean,
                 :FDP_BH_mean, :Power_BH_mean]]; allrows = true)
println()
