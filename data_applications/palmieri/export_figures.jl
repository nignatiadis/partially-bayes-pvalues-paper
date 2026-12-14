# After run_chains.jl and rb_chains.jl, run on the cluster from data_applications/palmieri:
# julia --project=output/chains_202612/chain_1/env export_figures.jl

using CSV, DataFrames, Distributions, Empirikos, EmpirikosBNP, JLD2, StaticArrays, Statistics

const DIR = joinpath(@__DIR__, "output", "chains_202612")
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

# Fig. 5a. Pool the draws before computing the quantile for each gene.
function normal_quantiles(files)
    B = length(files) * (settings.batch ÷ settings.thin)
    sigmas = Matrix{Float64}(undef, length(data.observed), B)
    b = 0
    for file in files
        assignments, variances = load(file, "assignments", "component_variances")
        for j in axes(assignments, 2)
            b += 1
            sigmas[:, b] = sqrt.(variances[j][assignments[:, j]])
        end
    end
    @assert b == B
    [quantile(MixtureModel(Normal.(0, row)), 0.9995) / sqrt(12) for row in eachrow(sigmas)]
end

# With 240,000 draws we only need the 241 largest absolute means per gene.
function keep_largest!(top, smallest, zbars)
    for j in axes(zbars, 2), i in axes(zbars, 1)
        z = abs(zbars[i, j])
        if z > smallest[i]
            col = view(top, :, i)
            col[argmin(col)] = z
            smallest[i] = minimum(col)
        end
    end
end

# Figs. 5a and 5b. Read the imputed means and the corresponding trees together.
function polya_quantiles(files)
    B = length(files) * (settings.batch ÷ settings.thin)
    rank = 1 + (B - 1) * 0.999
    k = B - floor(Int, rank) + 1
    n = length(data.observed)
    top, smallest = zeros(k, n), zeros(n)

    x = range(-4, 4, length=400)
    densities = Matrix{Float64}(undef, length(x), B)
    b = 0
    for file in files
        zbars, trees = load(file, "zbars", "trees")
        keep_largest!(top, smallest, zbars)
        for j in axes(zbars, 2)
            b += 1
            layers = [trees.branches[(2^l - 1):(2^(l+1) - 2), j] for l in 1:prior.J]
            tree = LocationScale(trees.locations[j], trees.scales[j], EmpirikosBNP.PolyaTree(prior, layers))
            densities[:, b] = pdf(tree, x)
        end
    end
    @assert b == B

    # Same interpolation as quantile(abs.(row), 0.999) in merge_and_analyze.jl.
    sort!(top, dims=1)
    f = rank - floor(rank)
    qs = (1-f) * top[1, :] + f * top[2, :]

    lower = [quantile(row, 0.005) for row in eachrow(densities)]
    upper = [quantile(row, 0.995) for row in eachrow(densities)]
    density = (; x=collect(x), lower, upper, median=median.(eachrow(densities)),
        final_draw=densities[:, end], normal=pdf.(Normal(), x))
    qs, density
end

normal_q = normal_quantiles(batches("normal_dp"))
polya_q, density = polya_quantiles(batches("polya"))
mu_hats, vars, ttest_pvals = data.observed, var.(eachrow(data.differences)), data.ttest_pvals
jldsave(joinpath(DIR, "palmieri_figures.jld2"); mu_hats, vars, ttest_pvals,
    normal_pb, polya_count, polya_pb, genes, normal_q, polya_q, density, data_sha256=settings.data_sha256)
