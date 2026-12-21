# Average the conditional tail probabilities for the 400 smallest counting
# p-values. Each job processes 100,000 sweeps of one of the four chains.
using EmpirikosBNP, Distributions, CSV, JLD2, StaticArrays, DataFrames
include("chain_tools.jl")

dir, task = ARGS
chains = [joinpath(dir, "chain_$c") for c in 1:4]
data, prior = load(joinpath(first(chains), "design.jld2"), "data", "base_polya")
counting_pvals = hcat([CSV.File(joinpath(c, "polya", "pvalues.csv")).pvalue for c in chains]...)
genes = sortperm(vec(mean(counting_pvals, dims=2)))[1:400]

part(i) = joinpath(dir, "probabilities_$i.jld2")
if task != "combine"
    i = parse(Int, task)
    chain = chains[cld(i, 10)]
    start = 100_000 * mod(i-1, 10)
    probs = zeros(length(genes), 1000)
    col = 0
    for b in start+1000:1000:start+100_000
        trees, A, V = load(joinpath(chain, "polya", "draws_$b.jld2"),
                           "trees", "assignments", "component_variances")
        for j in 2:2:size(A, 2)  # every 100th sweep
            global col += 1
            layers = [trees.branches[2^l-1:2^(l+1)-2, j] for l in 1:prior.J]
            tree = LocationScale(trees.locations[j], trees.scales[j], EmpirikosBNP.PolyaTree(prior, layers))
            σs = sqrt.(V[j][A[genes, j]])
            probs[:, col] = EmpirikosBNP._pval_custom.(data.configs[genes], data.observed[genes], σs, Ref(tree))
        end
    end
    @assert col == 1000 && all(isfinite, probs)
    jldsave(part(i); genes, probs)
    exit()
end

# Keep the draws in sweep order for the MCMC diagnostics.
function read_part(i)
    ids, probs = load(part(i), "genes", "probs")
    @assert ids == genes
    probs
end
R = [reduce(hcat, read_part.(i:i+9)) for i in 1:10:40]
rb_pvals = reduce(hcat, [vec(mean(r, dims=2)) for r in R])  # genes × chains
pooled = vec(mean(rb_pvals, dims=2))

# Tables S2 and S3. Each column contains the oracle p-values from one chain.
rows = map(eachindex(genes)) do g
    draws = stack(r[g, :] for r in R)
    (; rhat, ess) = chain_diagnostics(draws)
    mcse = std(draws) / sqrt(ess)
    (; gene=genes[g], symbol=data.metadata.SYMBOL[genes[g]], pvalue=pooled[g],
       rhat, ess, mcse, relative_mcse=mcse / pooled[g])
end
diagnostics = DataFrame(rows)
CSV.write(joinpath(dir, "diagnostics_by_gene.csv"), diagnostics)
println("per-gene R-hat: max ", round(maximum(diagnostics.rhat), digits=3),
    "; ESS: median ", round(Int, median(diagnostics.ess)), ", min ", round(Int, minimum(diagnostics.ess)))
println("Median relative MCSE: ", median(diagnostics.relative_mcse))
println("Relative MCSE of smallest p-value: ", diagnostics.relative_mcse[argmin(pooled)])
println("Within two MCSEs of 0.001: ", sum(abs.(pooled .- 0.001) .<= 2 .* diagnostics.mcse))

# Threshold 0.001 as in the paper: RB p-values for the selected genes, counting p-values for the rest
pvals = copy(counting_pvals)
pvals[genes, :] = rb_pvals
pooled_pvals = vec(mean(counting_pvals, dims=2))
pooled_pvals[genes] = pooled
discoveries = [Set(findall(p .<= 0.001)) for p in eachcol(pvals)]
println("p <= 0.001: per chain ", length.(discoveries), ", pooled ", sum(pooled_pvals .<= 0.001),
    ", in every chain ", length(intersect(discoveries...)), ", in some chain ", length(union(discoveries...)))
println("genes with pooled p in [0.0008, 0.00125]: ", sum(0.0008 .<= pooled_pvals .<= 0.00125))

normal_pb = mean([CSV.File(joinpath(c, "normal_dp", "pvalues.csv")).pvalue for c in chains])
ttest = data.ttest_pvals
println("Discoveries at 0.001 (t-test, Normal PB, Pólya PB) ",
        count.(<=(0.001), (ttest, normal_pb, pooled_pvals)))

if data.sign_flips === nothing
    # Table S3, in increasing order of the unrounded p-values.
    ranked = sort(diagnostics, :pvalue)
    below = last(findall(<(0.001), ranked.pvalue), 5)
    above = first(findall(>(0.001), ranked.pvalue), 5)
    CSV.write("results/palmieri_mcse.csv",
              ranked[vcat(below, above), [:symbol, :pvalue, :mcse, :relative_mcse]])

    normal = CSV.File(joinpath(dir, "normal_boundary.csv"))
    polya = CSV.File(joinpath(dir, "boundary.csv"))
    @assert normal.vars == polya.vars == var.(eachrow(data.differences))
    CSV.write("results/palmieri.csv", (; mean=data.observed, variance=normal.vars,
              ttest, normal_pb, polya_pb=pooled_pvals,
              normal_boundary=normal.boundary, polya_boundary=polya.boundary))
else
    CSV.write("results/palmieri_flip.csv", (; ttest, normal_pb, polya_pb=pooled_pvals))
end
