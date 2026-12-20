# Section 6.1 and Supplement J.1. The Normal PB fit initializes both Pólya samplers.
using Empirikos, EmpirikosBNP, Distributions, StatsBase, Random, HypothesisTests, JLD2
using RCall, MosekTools
using StaticArrays: SVector
include("sampling.jl")
include("comparisons.jl")

study, id = ARGS
task = parse(Int, id)
symmetric = study == "location"
@assert VERSION == v"1.10.14" && study in ("location", "median")
folder = mkpath(joinpath("runs", study))
file = joinpath(folder, "$task.jld2")
isfile(file) && exit()

n, K = 10_000, 12
if symmetric
    scales = (Dirac(1.0), Uniform(0.5, 2.0))
    G, ξ, seed = collect(Iterators.product(scales, 1:0.5:3, 1:100))[task]
    noise = PGeneralizedGaussian(0, 1, ξ)
    noise = noise / std(noise)
    effect = 2.5
else
    seed = task
    noise = Exponential() - log(2)
    effect = 1.5
end

# Replicate r uses the (r+1)st data set in the stream, as in the original runs.
Random.seed!(1)
Z = rand(noise, n, K)
alternatives = sample(1:n, 1000, replace=false)
σ² = symmetric ? rand(G, n) : ones(n)
for r in 1:seed
    Z .= rand(noise, n, K)
    alternatives .= sample(1:n, 1000, replace=false)
    if symmetric
        σ² .= rand(G, n)
    end
end
is_alt = falses(n)
is_alt[alternatives] .= true
Z = (Z .+ is_alt .* (effect / sqrt(K))) .* sqrt.(σ²)

iid = EmpirikosBNP.IIDSample.(collect.(eachrow(Z)))
means = mean.(getproperty.(iid, :Z))
observed = symmetric ? means : median.(getproperty.(iid, :Z))
ss = Empirikos.ScaledChiSquareSample.(var.(EmpirikosBNP.iid_samples.(iid)), K - 1)
configs = map(EmpirikosBNP.ConfigurationSample.(iid)) do x
    EmpirikosBNP.ConfigurationSample(SVector{12}(x.configuration), x.S², x.Z̄)
end

if symmetric
    ttest = pvalue.(OneSampleTTest.(response.(iid)))
    flip = signflip(Z)
    R"""
    source("simulations/SENS_standalone.R")
    set.seed($(82000 + task))
    sens <- SENS($Z, 0.1, option="Gaussian")$de
    """
    @rget sens
    epb_test = Empirikos.EmpiricalPartiallyBayesTTest(α=0.1, solver=Mosek.Optimizer)
    epb = fit(epb_test, Empirikos.NormalChiSquareSample.(means .* sqrt(K), ss)).pvalue
    oracle_sigma = EmpirikosBNP._pval_custom.(configs, means, sqrt.(σ²), Ref(noise); rtol=0.01)
    oracle_G = G isa Dirac ? oracle_sigma : oracle_pvalue.(eachrow(Z), Ref(kernel(ξ)))
else
    sign_test = min.(pvalue.(SignTest.(response.(iid))), 1)
    sens = nothing
end

settings = (; task, n, K, burnin=100_000, retained=100_000, chunk=1000,
            initial_sd=0.5, rb_thin=100, rb_cutoff=0.1)
Random.seed!(72000 + task)
dp = EmpirikosBNP.NealAlgorithm2(ss; α_dist=Gamma(2, 2))
dp, normal, _ = compact_chain!(dp, means, settings, folder, "dp_$task")

base = TDist(8) / std(TDist(8))
pt = PolyaTreeDistribution(base = symmetric ? Empirikos.fold(base) : base, J=8, α=1.0,
    ρ=EmpirikosBNP.PTFun(; inner_multiplier=20.0, inner_power=2,
        boundary_multiplier=0.1, boundary_power=0, symmetric),
    symmetrized=symmetric, median_centered=!symmetric)
Random.seed!(73000 + task)
sampler = EmpirikosBNP.NealAlgorithm8Polya(configs; base_polya=pt, neal_cp=deepcopy(dp))
EmpirikosBNP.start_at_normal!(sampler, settings.initial_sd)

# The fitted sampler draws the mean. Shift by median minus mean for the median test.
shift = symmetric ? 0 : observed .- means
density_grid = symmetric ? (-4:0.01:4) : (-2:0.01:5)
density_path = seed == 1 ? joinpath(folder, "density_$task.bin") : nothing
_, polya, draws = compact_chain!(sampler, observed, settings, folder, "polya_$task";
                                density_path, density_grid, shift)
if !symmetric
    configs = EmpirikosBNP._median_config.(configs, means, observed)
    oracle = exponential_oracle.(configs, observed)
end
units = findall(polya .<= settings.rb_cutoff)
polya[units] = rb_pvals(draws, pt, configs, observed, units)
pvalues = symmetric ? (; ttest, flip, oracle_sigma, oracle_G, epb, normal, polya) :
                      (; sign_test, oracle, polya)
bands = seed == 1 ? density_bands(density_path, settings.retained; grid=density_grid) : nothing
jldsave(file * ".next"; task, seed, is_alt, pvalues, sens, bands)
mv(file * ".next", file)
if seed != 1
    for model in ("dp", "polya"), ext in ("jld2", "csv")
        rm(joinpath(folder, "$(model)_$task.$ext"))
    end
end
