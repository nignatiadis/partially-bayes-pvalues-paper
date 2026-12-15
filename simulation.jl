task_id = parse(Int, ARGS[1])  # SLURM_ARRAY_TASK_ID

using Pkg
Pkg.activate(".")

using MultipleTesting
using EmpirikosBNP
using Empirikos
using Distributions
using HypothesisTests
using StatsBase
using Random
using JLD2
using RCall
using MosekTools
using StaticArrays: SVector
using FileWatching.Pidfile: mkpidlock
include("simulation_sampling.jl")

dir = @__DIR__
VERSION == v"1.10.14" || error("Use Julia 1.10.14 for this study")
output = mkpath(get(ENV, "STUDY_OUTPUT", joinpath(dir, "simulation_results_lts")))
store_name = joinpath(output, "method_res_$(task_id).jld2")
task_lock = mkpidlock(store_name * ".pid"; wait = false)
atexit(() -> close(task_lock))
isfile(store_name) && exit(0)

# Overal simulation strategy

# Uniform, Normal, Laplace
# K=12 (for now), 
# All variances the same, or variances two point prior
# 10% alternatives?
# Report avg number null p-values <= 0.01 & power
# FDR of BH at 0.1 & power_BH
# Repeat: 50 times for each setting?
# Store results objects, p-values, power results.
# Both t and Normal base measures.

n = 10_000
n1 = 1_000 #alternative proportion
K = 12
α_bh = 0.1
α_pval = 0.01

variance_distributions = (
    Dirac = Dirac(1.0),
    Uniform = Uniform(0.5, 2.0)
)

subbotin_parameters = (1.0, 1.5, 2.0, 2.5, 3.0)


seeds = 1:100

key_combinations = collect(Iterators.product(variance_distributions, subbotin_parameters, seeds))

variance_dbn, subbotin_param, seed = key_combinations[task_id]
effect_size = 2.5

dbn = PGeneralizedGaussian(0, 1, subbotin_param) / std(PGeneralizedGaussian(0, 1, subbotin_param))

Random.seed!(1)
Zs_mat_init =  rand(dbn, n, K)
Hs = sample(1:n,n1, replace=false)
σs_squared = rand(variance_dbn, n)
for i in Base.OneTo(seed)
    Zs_mat_init .= rand(dbn, n, K)
    Hs .= sample(1:n,n1, replace=false)
    σs_squared .= rand(variance_dbn, n)
end
σs = sqrt.(σs_squared)
Hs_bool = falses(n)
Hs_bool[Hs] .= true
μs = zeros(n)
μs[Hs_bool] .= effect_size ./ sqrt(K)
Zs_mat = (Zs_mat_init .+ μs) .* σs

iidsamples = EmpirikosBNP.IIDSample.(collect.(eachrow(Zs_mat)))
mu_hats = mean.(getfield.(iidsamples, :Z))
vars = var.(EmpirikosBNP.iid_samples.(iidsamples))



# evaluation if only have indicator of discoveries
function evaluate_rjs(Hs, rj_idx)
    discoveries = sum(rj_idx)
    true_discoveries = sum(rj_idx .& Hs)
    false_discoveries = discoveries - true_discoveries
    FDP = false_discoveries / max(discoveries, 1)
    Power = true_discoveries / max( sum(Hs), 1)

    (   
    FDP_BH = FDP, 
    Power_BH = Power, 
    discoveries_BH = discoveries
    )
end

# evaluation with p-values
function evaluate_pvals(Hs, pvals; α_pval = α_pval, α_bh = α_bh)

    uniformity_pval = mean(pvals[.! Hs_bool] .<= α_pval) 
    power_pval = mean(pvals[Hs_bool] .<= α_pval)
    discoveries_pval = sum(pvals .<= α_pval)

    bh_pvals = MultipleTesting.adjust(pvals, BenjaminiHochberg())
    rj_idx = bh_pvals .<= α_bh
    bh_results = evaluate_rjs(Hs, rj_idx)
    (
        Uniformity_Pval = uniformity_pval,
        Power_Pval = power_pval,
        discoveries_Pval = discoveries_pval,
        bh_results...
    )
end



# SENS 

sens_file = joinpath(dir, "SENS", "SENS_standalone.R")
R"""
source($(sens_file))
"""


R"""
set.seed($(81000 + task_id))
FDR_res_general <- SENS($Zs_mat, $α_bh, option='General')
set.seed($(82000 + task_id))
FDR_res_gaussian <- SENS($Zs_mat, $α_bh, option='Gaussian')
"""
R"""
SENS_rjs_general = FDR_res_general$de
SENS_rjs_gaussian = FDR_res_gaussian$de
"""
@rget SENS_rjs_general
@rget SENS_rjs_gaussian


ttests = OneSampleTTest.(response.(iidsamples))
ttest_pvals = pvalue.(ttests)

Ss = Empirikos.ScaledChiSquareSample.(vars, nobs.(iidsamples) .- 1)
config_samples = EmpirikosBNP.ConfigurationSample.(iidsamples)
# Keep the existing sufficient statistics when changing configuration storage.
config_samples = map(config_samples) do sample
    EmpirikosBNP.ConfigurationSample(SVector{K}(sample.configuration), sample.S², sample.Z̄)
end
muhat_scaled = mu_hats .* sqrt.(nobs.(iidsamples))


Zs_Ss = Empirikos.NormalChiSquareSample.(muhat_scaled, Ss)
# Run EPB:

epb =  Empirikos.EmpiricalPartiallyBayesTTest(;α=α_bh, solver=Mosek.Optimizer)
epb_pvals = try
    fit(epb, Zs_Ss).pvalue
catch err
    @warn "EPB failed" err  # the NPMLE solver fails on a few datasets; EPB is then left out for this task
    nothing
end


# Partially Bayes method

settings = (; task_id, n, K, burnin = 100_000, retained = 100_000, chunk = 1_000, rb_thin = 100, rb_cutoff = 0.1)
Random.seed!(72000 + task_id)
neal2 = EmpirikosBNP.NealAlgorithm2(Ss; α_dist = Gamma(2, 2))
neal2, dp_windows = compact_chain!(neal2, mu_hats, settings, output, "normal_dp_$task_id")
neal2_pvals = dp_windows.full


pt = PolyaTreeDistribution(base=Empirikos.fold(TDist(8)/std(TDist(8))), 
    J=8, α=1.0, 
    ρ = EmpirikosBNP.PTFun(;inner_multiplier=20.0, inner_power=2, 
        boundary_multiplier=0.1, boundary_power=0, symmetric=true),  #  ρ = (j,k) -> k == 2^(j-1) ? 0.5 : 20*j^2,
    symmetrized=true,
    median_centered=false)


Random.seed!(73000 + task_id)
neal8polya = EmpirikosBNP.NealAlgorithm8Polya(config_samples; base_polya=pt, neal_cp=deepcopy(neal2))
density_path = seed == 1 ? joinpath(output, "density_$task_id.bin") : nothing
_, polya_windows, polya_draws = compact_chain!(neal8polya, mu_hats, settings, output, "polya_$task_id"; density_path)
neal_polya_pvals = polya_windows.full

# Rao-Blackwellized p-values from every rb_thin-th retained draw, for the units whose counting
# p-value is at most rb_cutoff; the counting p-values elsewhere.
rb_units = findall(neal_polya_pvals .<= settings.rb_cutoff)
neal_polya_rb_pvals = copy(neal_polya_pvals)
neal_polya_rb_pvals[rb_units] = rb_pvals(polya_draws, pt, config_samples, mu_hats, rb_units)
oracle_pvals = EmpirikosBNP._pval_custom.(config_samples, mu_hats, σs, Ref(dbn); rtol=0.01)



results = (
    ttest = evaluate_pvals(Hs_bool, ttest_pvals),
    neal2 = evaluate_pvals(Hs_bool, neal2_pvals),
    neal_polya = evaluate_pvals(Hs_bool, neal_polya_pvals),
    neal_polya_rb = evaluate_pvals(Hs_bool, neal_polya_rb_pvals),
    oracle = evaluate_pvals(Hs_bool, oracle_pvals),
    sens_general = evaluate_rjs(Hs_bool, Bool.(SENS_rjs_general)),
    sens_gaussian = evaluate_rjs(Hs_bool, Bool.(SENS_rjs_gaussian)),
    epb = isnothing(epb_pvals) ? nothing : evaluate_pvals(Hs_bool, epb_pvals)
)


jldsave(
    store_name * ".next";
    results = results,
    pvalues = (; ttest = ttest_pvals, epb = epb_pvals, oracle = oracle_pvals,
        neal2 = neal2_pvals, neal_polya = neal_polya_pvals,
        neal_polya_rb = neal_polya_rb_pvals),
    rb_units,
    sens_decisions = (; general = Bool.(SENS_rjs_general), gaussian = Bool.(SENS_rjs_gaussian)),
    pb_windows = (; neal2 = dp_windows, neal_polya = polya_windows),
    Hs_bool, settings, julia_version = VERSION,
    tree_bands = seed == 1 ? density_bands(density_path, settings.retained) : nothing,
    seed = seed,
    noise_dbn = dbn,
    subbotin_param = subbotin_param,  
    variance_dbn = variance_dbn,
    effect_size = effect_size,
    K = K,
    n = n,
    n1 = n1,
    task_id = task_id
)

mv(store_name * ".next", store_name)
rm(joinpath(output, "normal_dp_$task_id.jld2"))
rm(joinpath(output, "polya_$task_id.jld2"))
seed == 1 && rm(density_path)



