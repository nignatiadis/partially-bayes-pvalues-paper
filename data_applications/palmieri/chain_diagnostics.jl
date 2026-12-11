# R-hat and ESS of the retained Polya traces of run_chains.jl output, and agreement of the
# per-gene counting p-values across chains.
#   julia --project=../.. chain_diagnostics.jl [DIR] [SKIP=0]   (DIR defaults to output/chains_202612)
# Chains are truncated to the shortest one, so this also works while they are running. The R-hat/ESS
# table leaves out the first SKIP retained sweeps; the p-values are always over all retained sweeps.
using CSV, DataFrames
include("chain_tools.jl")

const DIR = abspath(get(ARGS, 1, joinpath(@__DIR__, "output", "chains_202612")))
const SKIP = parse(Int, get(ARGS, 2, "0"))
const QUANTITIES = [:clusters, :logalpha, :mean_variance, :raw_tree_variance,
    :density_0, :density_1, :density_2]

# Tree densities are written as LogarithmicNumbers, e.g. "+exp(-0.89)".
parsecell(x::Real) = Float64(x)
parsecell(x::AbstractString) = (m = match(r"^\+?exp\((.*)\)$", x);
    m === nothing ? parse(Float64, x) : exp(parse(Float64, m[1])))

function read_trace(folder)
    files = filter(f -> startswith(f, "retained_") && endswith(f, ".csv"), readdir(folder))
    sort!(files; by = f -> parse(Int, match(r"\d+", f).match))
    trace = reduce(vcat, [CSV.read(joinpath(folder, f), DataFrame; types = String) for f in files])
    DataFrame([c => parsecell.(trace[!, c]) for c in QUANTITIES])
end

chain_dirs = sort(filter(d -> isdir(joinpath(DIR, d, "polya")), readdir(DIR)))
traces = [read_trace(joinpath(DIR, d, "polya")) for d in chain_dirs]
n = minimum(nrow, traces)
println("$(length(traces)) chains in $DIR, first $n retained sweeps each; R-hat/ESS on sweeps $(SKIP + 1)-$n\n")
@printf("%-18s %8s %26s %26s %9s %7s\n", "quantity", "R-hat", "mean per chain", "ESS per chain", "ESS total", "n/ESS")
for q in QUANTITIES
    chains = [t[(SKIP + 1):n, q] for t in traces]
    e = ess.(chains)
    @printf("%-18s %8.3f %26s %26s %9.0f %7.0f\n", q, split_rhat(chains),
        join((@sprintf("%.3g", mean(c)) for c in chains), " "),
        join((@sprintf("%.0f", x) for x in e), " "), sum(e), (n - SKIP) / mean(e))
end

# Means per block of 100k retained sweeps: does each chain switch between tail regimes?
for q in (:raw_tree_variance, :density_2)
    println("\n$q, mean per block of 100k sweeps")
    for (d, t) in zip(chain_dirs, traces)
        blocks = [mean(t[r, q]) for r in Iterators.partition(1:n, 100_000)]
        println(rpad(d, 9), join((@sprintf("%7.3g", b) for b in blocks), " "))
    end
end

# Per-gene counting p-values (pvalues.csv is rewritten after every batch of each chain).
P = reduce(hcat, [CSV.read(joinpath(DIR, d, "polya", "pvalues.csv"), DataFrame).pvalue for d in chain_dirs])
pooled = vec(mean(P; dims = 2))
small = sortperm(pooled)[1:count(<=(1e-3), pooled)]
L = log10.(P[small, :])
spread = vec(std(L; dims = 2))
println("\n$(length(small)) genes with pooled p <= 1e-3")
@printf("sd of log10 p across chains: median %.3f, 90%% quantile %.3f\n", median(spread), quantile(spread, 0.9))
println("mean of log10 p minus log10 pooled p, per chain: ",
    join((@sprintf("%.3f", x) for x in mean(L .- log10.(pooled[small]); dims = 1)), " "))
println("correlation of log10 p between chains:")
foreach(r -> println(join((@sprintf("%6.3f", x) for x in r), " ")), eachrow(cor(L)))

println()
threshold_summary(P, pooled)

println("\n30 smallest pooled p-values: gene, pooled, per chain")
for g in sortperm(pooled)[1:30]
    @printf("%6d %9.2e  %s\n", g, pooled[g], join((@sprintf("%9.2e", x) for x in P[g, :]), " "))
end
