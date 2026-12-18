# Rao-Blackwellized Pólya p-values for the GENES genes with the smallest counting p-values, from the
# draws saved by run_chains.jl: every STEP-th saved draw after the first SKIP retained sweeps.
# Each draw contributes the exact null tail probability given its tree and the gene's cluster variance.
# julia --project=../.. rb_chains.jl [DIR] [GENES] [STEP] [SKIP]
# For the parallel calculation, see submit_rb.sh.
using EmpirikosBNP
using Distributions
using CSV
using DataFrames
using JLD2
include("chain_tools.jl")

DIR = get(ARGS, 1, joinpath(@__DIR__, "output", "chains_202612"))
GENES = parse(Int, get(ARGS, 2, "400"))
STEP = parse(Int, get(ARGS, 3, "1"))
SKIP = parse(Int, get(ARGS, 4, "0"))

chains = filter(d -> isdir(joinpath(DIR, d, "polya")), readdir(DIR))
# data (sign-flipped for --flip runs) and Pólya tree prior used by the chains
data, prior = load(joinpath(DIR, chains[1], "design.jld2"), "data", "base_polya")

batch(file) = parse(Int, split(file, r"[_.]")[2])
draw_files(chain) = sort(filter(f -> startswith(f, "draws_") && endswith(f, ".jld2"),
    readdir(joinpath(DIR, chain, "polya"))), by = batch)
cutoff = minimum(batch(last(draw_files(chain))) for chain in chains)  # same sweeps for every chain

counting_pvals = reduce(hcat, [CSV.read(joinpath(DIR, chain, "polya", "pvalues.csv"), DataFrame).pvalue for chain in chains])
genes = sortperm(vec(mean(counting_pvals, dims=2)))[1:GENES]

# genes × draws matrix of tail probabilities
function rb_draws(chain, start=SKIP, stop=cutoff)
    tail_probs = Vector{Float64}[]
    used = 0
    for f in draw_files(chain)
        start < batch(f) <= stop || continue
        b = load(joinpath(DIR, chain, "polya", f))
        trees = b["trees"]
        for j in 1:size(b["assignments"], 2)
            used += 1
            used % STEP == 0 || continue
            layers = [trees.branches[(2^l - 1):(2^(l + 1) - 2), j] for l in 1:prior.J]
            tree = LocationScale(trees.locations[j], trees.scales[j], EmpirikosBNP.PolyaTree(prior, layers))
            σs = sqrt.(b["component_variances"][j][b["assignments"][genes, j]])
            push!(tail_probs, EmpirikosBNP._pval_custom.(data.configs[genes], data.observed[genes], σs, Ref(tree)))
        end
    end
    println("$chain: $(length(tail_probs)) draws")
    reduce(hcat, tail_probs)
end

if length(ARGS) == 6
    # Ten consecutive blocks per chain. Reassemble in sweep order for split R-hat and ESS.
    folder, task = ARGS[5:6]
    @assert length(chains) == 4 && SKIP % 1000 == 0 && (cutoff - SKIP) % 10_000 == 0
    width = (cutoff - SKIP) ÷ 10
    @assert width % (50 * STEP) == 0
    part(i) = joinpath(folder, "part_$i.jld2")
    if task != "combine"
        i = parse(Int, task)
        chain = chains[cld(i, 10)]
        start = SKIP + width * mod(i - 1, 10)
        probs = rb_draws(chain, start, start + width)
        @assert size(probs) == (GENES, width ÷ (50 * STEP)) && all(isfinite, probs)
        jldsave(part(i); genes, probs)
        exit()
    end
    function read_part(i)
        ids, probs = load(part(i), "genes", "probs")
        @assert ids == genes && size(probs) == (GENES, width ÷ (50 * STEP))
        probs
    end
    R = [reduce(hcat, read_part.(i:i+9)) for i in 1:10:40]
else
    R = rb_draws.(chains)
end
jldsave(joinpath(DIR, "rb_chains.jld2"); genes, cutoff, STEP, SKIP, chain_dirs = chains, R)

rb_pvals = reduce(hcat, [vec(mean(r, dims=2)) for r in R])  # genes × chains
pooled = vec(mean(rb_pvals, dims=2))

# Monte Carlo standard error of each chain's p-value, from 20 batch means
mcse(x) = std([mean(b) for b in Iterators.partition(x, length(x) ÷ 20)][1:20]) / sqrt(20)
rel_mcse = reduce(hcat, [mcse.(eachrow(r)) for r in R]) ./ rb_pvals

spread = std.(eachrow(log10.(rb_pvals)))
expected = sqrt.(mean.(eachrow(rel_mcse .^ 2))) ./ log(10)
println("sd of log10 p across chains: median ", round(median(spread), digits=3),
    " (", round(median(expected), digits=3), " expected from Monte Carlo error)")

rhats = [rhat([r[g, :] for r in R]) for g in eachindex(genes)]
esses = [sum(ess(r[g, :]) for r in R) for g in eachindex(genes)]
println("per-gene R-hat: max ", round(maximum(rhats), digits=3),
    "; total ESS: median ", round(Int, median(esses)), ", min ", round(Int, minimum(esses)))

# Threshold 0.001 as in the paper: RB p-values for the selected genes, counting p-values for the rest
pvals = copy(counting_pvals)
pvals[genes, :] = rb_pvals
pooled_pvals = vec(mean(counting_pvals, dims=2))
pooled_pvals[genes] = pooled
discoveries = [Set(findall(p .<= 0.001)) for p in eachcol(pvals)]
println("p <= 0.001: per chain ", length.(discoveries), ", pooled ", sum(pooled_pvals .<= 0.001),
    ", in every chain ", length(intersect(discoveries...)), ", in some chain ", length(union(discoveries...)))
println("genes with pooled p in [0.0008, 0.00125]: ", sum(0.0008 .<= pooled_pvals .<= 0.00125))

println("\n30 smallest: gene, pooled p, p per chain, relative Monte Carlo error per chain")
for g in sortperm(pooled)[1:30]
    println(genes[g], "  ", round(pooled[g], sigdigits=3), "  ", round.(rb_pvals[g, :], sigdigits=3),
        "  ", round.(rel_mcse[g, :], digits=2))
end
