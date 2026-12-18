# julia --project=. noisy_bias/analyze.jl [signed]

using JLD2, CSV, DataFrames, Statistics

dir = get(ENV, "NOISY_BIAS_OUTPUT", joinpath(@__DIR__, "results"))
signed_effects = ARGS == ["signed"]
isempty(ARGS) || signed_effects || error("Expected no argument or signed")
signed_effects && (dir = joinpath(dir, "signed"))
files = filter(endswith(".jld2"), readdir(dir; join = true))

rows = NamedTuple[]
for f in files
    γ, seed, results = load(f, "γ", "seed", "results")
    for (method, m) in results
        push!(rows, (; gamma = γ, seed, method = String(method), m...))
    end
end
df = DataFrame(rows)

metrics = [:Uniformity_Pval, :Power_Pval, :FDP_BH, :Power_BH]
se(x) = std(x) / sqrt(length(x))
summary = combine(groupby(df, [:gamma, :method]), nrow => :n_seeds,
                  [m => mean => Symbol(m, :_mean) for m in metrics]...,
                  [m => se => Symbol(m, :_se) for m in metrics]...)
sort!(summary, [:method, :gamma])

out = signed_effects ? dir : @__DIR__
signed_effects && CSV.write(joinpath(out, "by_seed.csv"), df)
CSV.write(joinpath(out, "aggregated_results.csv"), summary)
show(summary[:, [:method, :gamma, :n_seeds, :Uniformity_Pval_mean, :Power_Pval_mean,
                 :FDP_BH_mean, :Power_BH_mean]]; allrows = true, allcols = true)
println()
