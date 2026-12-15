# R-hat and ESS of the traces saved by run_chains.jl, leaving out the first SKIP retained sweeps.
# julia --project=../.. chain_diagnostics.jl [DIR] [SKIP]
using CSV
using DataFrames
include("chain_tools.jl")

DIR = get(ARGS, 1, joinpath(@__DIR__, "output", "chains_202612"))
SKIP = parse(Int, get(ARGS, 2, "0"))
QUANTITIES = ["clusters", "logalpha", "mean_variance", "raw_tree_variance", "density_0", "density_1", "density_2"]

batch(file) = parse(Int, split(file, r"[_.]")[2])

# tree densities are saved as e.g. "+exp(-0.89)"
function parse_number(x)
    m = match(r"exp\((.*)\)", x)
    isnothing(m) ? parse(Float64, x) : exp(parse(Float64, m[1]))
end

function read_trace(chain)
    folder = joinpath(DIR, chain, "polya")
    files = sort(filter(f -> startswith(f, "retained_"), readdir(folder)), by = batch)
    reduce(vcat, [CSV.read(joinpath(folder, f), DataFrame; types = String) for f in files])
end

chains = filter(d -> isdir(joinpath(DIR, d, "polya")), readdir(DIR))
traces = read_trace.(chains)
n = minimum(nrow, traces)  # chains may still be running
println("$(length(chains)) chains, retained sweeps $(SKIP + 1) to $n")

for q in QUANTITIES
    draws = [parse_number.(trace[(SKIP+1):n, q]) for trace in traces]
    esses = ess.(draws)
    println(rpad(q, 18), "R-hat = ", round(rhat(draws), digits=3),
        "   mean per chain = ", round.(mean.(draws), sigdigits=3),
        "   ESS per chain = ", round.(Int, esses), "   total ESS = ", round(Int, sum(esses)))
end

# The tree scale mixes slowest; its means over blocks of 100k sweeps show how long each chain takes to settle
println("\nraw_tree_variance, mean per block of 100k retained sweeps")
for (chain, trace) in zip(chains, traces)
    x = parse_number.(trace[1:n, "raw_tree_variance"])
    println(chain, ": ", [round(mean(block), sigdigits=3) for block in Iterators.partition(x, 100_000)])
end
