# After run_chains.jl and rb_chains.jl, run on the cluster from data_applications/palmieri:
# julia --project=output/chains_202612/chain_1/env export_figures.jl

using CSV, DataFrames, Distributions, Empirikos, EmpirikosBNP, JLD2, StaticArrays, Statistics

const DIR = get(ENV, "PALMIERI_DIR", joinpath(@__DIR__, "output", "chains_202612"))
const CHAINS = ["chain_$i" for i in 1:4]
const settings, data, prior = load(joinpath(DIR, "chain_1", "design.jld2"), "settings", "data", "base_polya")

function batches(model)
    folders = [joinpath(DIR, chain, model) for chain in CHAINS]
    retained = [only(CSV.read(joinpath(d, "summary.csv"), DataFrame).retained) for d in folders]
    @assert allequal(retained) && first(retained) % settings.batch == 0
    [joinpath(d, "draws_$b.jld2") for d in folders for b in settings.batch:settings.batch:first(retained)]
end

# Fig. 2a. As in rb_chains.jl, use the integrated p-values for the selected genes.
pvalues(model) = mean([CSV.read(joinpath(DIR, c, model, "pvalues.csv"), DataFrame).pvalue for c in CHAINS])
normal_pb = pvalues("normal_dp")
polya_count = pvalues("polya")
genes, R, chain_dirs, cutoff = load(joinpath(DIR, "rb_chains.jld2"), "genes", "R", "chain_dirs", "cutoff")
@assert chain_dirs == CHAINS
polya_pb = copy(polya_count)
polya_pb[genes] = mean([vec(mean(r, dims=2)) for r in R])
println("Integrated p-values for $(length(genes)) genes through sweep $cutoff.")

# Fig. 5b. The boundaries in Fig. 5a are computed in boundary.jl.
function polya_density(files)
    B = length(files) * (settings.batch ÷ settings.thin)
    x = range(-4, 4, length=400)
    densities = Matrix{Float64}(undef, length(x), B)
    b = 0
    for file in files
        trees = load(file, "trees")
        for j in axes(trees.branches, 2)
            b += 1
            layers = [trees.branches[(2^l - 1):(2^(l+1) - 2), j] for l in 1:prior.J]
            tree = LocationScale(trees.locations[j], trees.scales[j], EmpirikosBNP.PolyaTree(prior, layers))
            densities[:, b] = pdf(tree, x)
        end
    end
    @assert b == B

    lower = [quantile(row, 0.005) for row in eachrow(densities)]
    upper = [quantile(row, 0.995) for row in eachrow(densities)]
    (; x=collect(x), lower, upper, median=median.(eachrow(densities)),
        final_draw=densities[:, end], normal=pdf.(Normal(), x))
end

density = polya_density(batches("polya"))
mu_hats, vars, ttest_pvals = data.observed, var.(eachrow(data.differences)), data.ttest_pvals
jldsave(joinpath(DIR, "palmieri_figures.jld2"); mu_hats, vars, ttest_pvals,
    normal_pb, polya_count, polya_pb, genes, density, data_sha256=settings.data_sha256)
