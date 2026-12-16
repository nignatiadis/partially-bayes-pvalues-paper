# R-hat and ESS for independent chains of one median-simulation replicate (CHAIN=0,1,2,3 runs of simulation_median.jl).
# julia --project=. median_chain_diagnostics.jl DIR TASK    (DIR contains chain_0, chain_1, ...)
using CSV
using DataFrames
using Distributions
using JLD2
using MultipleTesting
include(joinpath("data_applications", "palmieri", "chain_tools.jl"))

DIR = ARGS[1]
TASK = parse(Int, ARGS[2])
QUANTITIES = ["clusters", "logalpha", "mean_variance", "raw_tree_variance", "density_0", "density_1", "density_2"]

# tree densities are saved as e.g. "+exp(-0.89)"
function parse_number(x)
    m = match(r"exp\((.*)\)", x)
    isnothing(m) ? parse(Float64, x) : exp(parse(Float64, m[1]))
end

chains = filter(d -> startswith(d, "chain_"), readdir(DIR))
traces = [CSV.read(joinpath(DIR, chain, "polya_$TASK.csv"), DataFrame; types = String) for chain in chains]
retained = [trace[trace.phase .== "retained", :] for trace in traces]
println("$(length(chains)) chains, $(minimum(nrow, retained)) retained sweeps each")

for q in QUANTITIES
    draws = [parse_number.(trace[!, q]) for trace in retained]
    esses = ess.(draws)
    println(rpad(q, 18), "R-hat = ", round(rhat(draws), digits=3),
        "   mean per chain = ", round.(mean.(draws), sigdigits=3),
        "   ESS per chain = ", round.(Int, esses), "   total ESS = ", round(Int, sum(esses)))
end

# Agreement of the Polya p-values across chains
results = [load(joinpath(DIR, chain, "method_res_$TASK.jld2")) for chain in chains]
P = reduce(hcat, [r["pvalues"].neal_polya for r in results])
H = results[1]["Hs_bool"]
discoveries = [Set(findall(adjust(collect(p), BenjaminiHochberg()) .<= 0.1)) for p in eachcol(P)]
println("\nBH at 0.1: discoveries per chain ", length.(discoveries), ", in every chain ", length(intersect(discoveries...)),
    ", in some chain ", length(union(discoveries...)))
println("FDP per chain ", [round(r["results"].neal_polya.FDP_BH, digits=3) for r in results])
println("null p <= 0.01 rate per chain ", round.(vec(mean(P[.!H, :] .<= 0.01, dims=1)), digits=4))

# 99% pointwise bands of the tree density (saved for seed 1) against the true noise density
for (chain, r) in zip(chains, results)
    b = r["tree_bands"]
    truth = pdf.(r["dbn"], b.grid)
    println(chain, ": band covers the truth at ", round(mean(b.lower .<= truth .<= b.upper), digits=2),
        " of the grid, mean width ", round(mean(b.upper .- b.lower), digits=3))
end
