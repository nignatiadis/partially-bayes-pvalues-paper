# R-hat and ESS of the retained Polya traces of run_chains.jl output.
#   julia --project=../.. chain_diagnostics.jl [DIR]   (DIR defaults to output/chains_202612)
# Chains are truncated to the shortest one, so this also works while they are running.
using CSV, DataFrames, Statistics, Distributions, Printf

const DIR = abspath(get(ARGS, 1, joinpath(@__DIR__, "output", "chains_202612")))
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

# Geyer initial monotone sequence ESS; autocorrelations are computed only up to the stopping lag.
function ess(x)
    n, z = length(x), x .- mean(x)
    v = sum(abs2, z) / n
    function ρ(k)
        c = 0.0
        @inbounds @simd for i in 1:(n - k)
            c += z[i] * z[i + k]
        end
        c / (n * v)
    end
    s, previous, k = 0.0, Inf, 0
    while 2k + 1 < n
        Γ = min(ρ(2k) + ρ(2k + 1), previous)
        Γ <= 0 && break
        s, previous, k = s + Γ, Γ, k + 1
    end
    n / (2s - 1)
end

# Rank-normalized split R-hat (Vehtari et al., 2021), on the bulk and on the folded tails.
function split_rhat(chains)
    n = minimum(length, chains) ÷ 2
    halves = [c[(h - 1) * n .+ (1:n)] for c in chains for h in 1:2]
    rhat(hs) = (m = length(hs); W = mean(var, hs); B = n * var(mean.(hs));
        sqrt(((n - 1) / n * W + B / n) / W))
    normal_ranks(hs) = (all = reduce(vcat, hs); r = invperm(sortperm(all));
        z = quantile.(Normal(), (r .- 3 / 8) ./ (length(all) + 1 / 4));
        collect(Iterators.partition(z, n)))
    folded = [abs.(h .- median(reduce(vcat, halves))) for h in halves]
    max(rhat(normal_ranks(halves)), rhat(normal_ranks(folded)))
end

chain_dirs = sort(filter(d -> isdir(joinpath(DIR, d, "polya")), readdir(DIR)))
traces = [read_trace(joinpath(DIR, d, "polya")) for d in chain_dirs]
n = minimum(nrow, traces)
println("$(length(traces)) chains in $DIR, first $n retained sweeps each\n")
@printf("%-18s %8s %26s %26s %9s %7s\n", "quantity", "R-hat", "mean per chain", "ESS per chain", "ESS total", "n/ESS")
for q in QUANTITIES
    chains = [t[1:n, q] for t in traces]
    e = ess.(chains)
    @printf("%-18s %8.3f %26s %26s %9.0f %7.0f\n", q, split_rhat(chains),
        join((@sprintf("%.3g", mean(c)) for c in chains), " "),
        join((@sprintf("%.0f", x) for x in e), " "), sum(e), n / mean(e))
end
