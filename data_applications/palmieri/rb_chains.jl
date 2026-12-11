# Rao-Blackwellized Polya p-values from the stored draws of run_chains.jl, for the genes with the
# smallest pooled counting p-values. Each draw contributes the exact null tail probability given
# its tree and the gene's cluster variance, instead of the indicator 1{|Zbar| >= |T|}. Both are
# recorded on the same draws, so per-gene R-hat and ESS of the two estimators can be compared.
#   julia --project=../.. rb_chains.jl [DIR] [GENES=400] [STEP=4] [SKIP=0]
# STEP=4 uses every 4th stored draw, after leaving out the first SKIP retained sweeps. All chains
# are cut at the same retained sweep.
using EmpirikosBNP, Empirikos, CSV, DataFrames, JLD2
include("chain_tools.jl")
const E = EmpirikosBNP
Base.include(E, joinpath(@__DIR__, "exact_polya_pvalue.jl"))

const DIR = abspath(get(ARGS, 1, joinpath(@__DIR__, "output", "chains_202612")))
const GENES = parse(Int, get(ARGS, 2, "400"))
const STEP = parse(Int, get(ARGS, 3, "4"))
const SKIP = parse(Int, get(ARGS, 4, "0"))

tree_prior() = PolyaTreeDistribution(
    base = Empirikos.fold(TDist(8) / std(TDist(8))), J = 8, α = 1.0,
    ρ = E.PTFun(; inner_multiplier = 20.0, inner_power = 2,
        boundary_multiplier = 0.1, boundary_power = 0, symmetric = true),
    symmetrized = true, median_centered = false)

restore_tree(prior, trees, j) = LocationScale(trees.locations[j], trees.scales[j],
    E.PolyaTree(prior, [copy(trees.branches[(2^l - 1):(2^(l + 1) - 2), j]) for l in 1:prior.J]))

table = CSV.read(joinpath(@__DIR__, "palmieri_pairwise.csv"), DataFrame)
differences = Matrix{Float64}(table[:, 4:end])
T = vec(mean(differences; dims = 2))
configs = [E.ConfigurationSample(configuration = differences[i, :] .- T[i]) for i in axes(differences, 1)]

chain_dirs = sort(filter(d -> isdir(joinpath(DIR, d, "polya")), readdir(DIR)))
draw_files(d) = sort(filter(f -> startswith(f, "draws_") && endswith(f, ".jld2"), readdir(joinpath(DIR, d, "polya")));
    by = f -> parse(Int, match(r"\d+", f).match))
last_draw(f) = parse(Int, match(r"\d+", f).match)
cutoff = minimum(last_draw(last(draw_files(d))) for d in chain_dirs)

counting = reduce(hcat, [CSV.read(joinpath(DIR, d, "polya", "pvalues.csv"), DataFrame).pvalue for d in chain_dirs])
genes = sortperm(vec(mean(counting; dims = 2)))[1:GENES]
println("$(length(chain_dirs)) chains, retained sweeps $(SKIP + 1)-$cutoff, $GENES genes, every $STEP-th stored draw")
flush(stdout)

prior = tree_prior()
function chain_rb(d)
    columns, indicators, raw_variance = Vector{Vector{Float64}}(), Vector{BitVector}(), Float64[]
    used = 0
    for f in draw_files(d)
        last_draw(f) <= cutoff || break
        last_draw(f) <= SKIP && continue
        b = load(joinpath(DIR, d, "polya", f))
        for j in axes(b["assignments"], 2)
            (used += 1) % STEP == 0 || continue
            tree = restore_tree(prior, b["trees"], j)
            vars = b["component_variances"][j]
            push!(columns, [E._pval_custom(configs[i], T[i], sqrt(vars[b["assignments"][i, j]]), tree)
                for i in genes])
            push!(indicators, [abs(b["zbars"][i, j]) >= abs(T[i]) for i in genes])
            push!(raw_variance, inv(b["trees"].scales[j]^2))
        end
    end
    reduce(hcat, columns), reduce(hcat, indicators), raw_variance
end

results = map(chain_dirs) do d
    t = @elapsed r = chain_rb(d)
    println("$d: $(size(r[1], 2)) draws in $(round(t / 60; digits = 1)) min"); flush(stdout)
    r
end
R, I = [r[1] for r in results], [r[2] for r in results]
jldsave(joinpath(DIR, "rb_chains.jld2"); genes, cutoff, STEP, chain_dirs, R, I,
    raw_variance = [r[3] for r in results])

# Per chain: RB mean and its batch-means standard error (20 batches of consecutive draws).
rb = reduce(hcat, [vec(mean(r; dims = 2)) for r in R])
mcse(x) = (b = 20; m = [mean(c) for c in Iterators.partition(x, length(x) ÷ b)][1:b]; std(m) / sqrt(b))
se = reduce(hcat, [[mcse(r[g, :]) for g in axes(r, 1)] for r in R])
pooled = vec(mean(rb; dims = 2))

println("\nraw tree variance over the used draws, per chain: ",
    join((@sprintf("%.3g", mean(r[3])) for r in results), " "))
L = log10.(rb)
spread = vec(std(L; dims = 2))
within = vec(sqrt.(mean((se ./ rb) .^ 2; dims = 2))) ./ log(10)
@printf("\nsd of log10 RB p across chains: median %.3f, 90%% quantile %.3f\n", median(spread), quantile(spread, 0.9))
@printf("expected from within-chain MC error alone: median %.3f\n", median(within))
println("mean of log10 RB p minus log10 pooled, per chain: ",
    join((@sprintf("%.3f", x) for x in mean(L .- log10.(pooled); dims = 1)), " "))
println("correlation of log10 RB p between chains:")
foreach(r -> println(join((@sprintf("%6.3f", x) for x in r), " ")), eachrow(cor(L)))

# Per-gene split R-hat and total ESS of the per-draw values whose mean is the p-value. Genes whose
# indicator never fires in some half-chain have no indicator R-hat.
rhat_rb = [split_rhat_mean([r[g, :] for r in R]) for g in eachindex(genes)]
rhat_ind = [split_rhat_mean([Float64.(x[g, :]) for x in I]) for g in eachindex(genes)]
ess_rb = [sum(ess(r[g, :]) for r in R) for g in eachindex(genes)]
ess_ind = [sum(ess(Float64.(x[g, :])) for x in I) for g in eachindex(genes)]
println("\nper-gene split R-hat and total ESS, RB vs indicator on the same draws")
@printf("%-18s %5s %24s %24s %18s\n", "pooled RB p", "genes", "R-hat RB: median max >1.01",
    "indicator: median max n/a", "ESS RB, indicator")
finite(f, x) = (y = filter(isfinite, x); isempty(y) ? NaN : f(y))
for (lo, hi) in ((0, 1e-4), (1e-4, 1e-3), (1e-3, 1))
    k = findall(p -> lo < p <= hi, pooled)
    isempty(k) && continue
    @printf("(%.0e, %.0e] %7d %8.3f %6.3f %8d %8.3f %6.3f %8d %9.0f %8.0f\n", lo, hi, length(k),
        median(rhat_rb[k]), maximum(rhat_rb[k]), count(>(1.01), rhat_rb[k]),
        finite(median, rhat_ind[k]), finite(maximum, rhat_ind[k]), count(!isfinite, rhat_ind[k]),
        median(ess_rb[k]), finite(median, ess_ind[k]))
end

# Genes with p <= 0.001: RB p-values for the selected genes, counting p-values for the rest.
function with_rb(p, values)
    p = copy(p)
    p[genes] .= values
    p
end
println()
threshold_summary(reduce(hcat, [with_rb(counting[:, k], rb[:, k]) for k in axes(rb, 2)]),
    with_rb(vec(mean(counting; dims = 2)), pooled))

println("\n30 smallest pooled RB p-values: gene, pooled, R-hat, per chain (relative MC error)")
for g in first(sortperm(pooled), 30)
    @printf("%6d %9.2e %6.3f  %s\n", genes[g], pooled[g], rhat_rb[g],
        join((@sprintf("%9.2e (%2.0f%%)", rb[g, k], 100se[g, k] / rb[g, k]) for k in axes(rb, 2)), " "))
end
