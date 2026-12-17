# julia --project=. pilot/median/median_rb_diagnostics.jl 600000
using CSV, JLD2
include("../../data_applications/palmieri/chain_tools.jl")

total = parse(Int, only(ARGS))
folder = "median_rb_$total"
path(c, b) = joinpath(folder, "chain_$(c)_$b.jld2")
units = load(path(0, 100_000), "units")
function read_chain(c)
    blocks = map(100_000:100_000:total-1) do b
        idx, R = load(path(c, b), "units", "R")
        @assert idx == units && size(R) == (length(units), 1000)
        R
    end
    reduce(hcat, blocks)
end
R = read_chain.(0:3)
rhats = [rhat([r[i, :] for r in R]) for i in eachindex(units)]
counting = [load(path(c, 100_000), "counting") for c in 0:3]
pvals = deepcopy(counting)
for (p, r) in zip(pvals, R)
    p[units] = vec(mean(r, dims=2))
end
pooled = mean(pvals)
CSV.write(joinpath(folder, "pvalues.csv"), (; unit = eachindex(pooled), counting = mean(counting), pooled,
    chain_0 = pvals[1], chain_1 = pvals[2], chain_2 = pvals[3], chain_3 = pvals[4]))
CSV.write(joinpath(folder, "rhat.csv"), (; unit = units, pvalue = pooled[units], rhat = rhats))
println("Split R-hat for $(length(units)) integrated p-values, median and maximum ", (median(rhats), maximum(rhats)))
println("Discoveries at 0.01 per chain ", count.(Ref(<=(0.01)), pvals), ", pooled ", count(<=(0.01), pooled))
