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
using QuadGK
using LogarithmicNumbers
using StaticArrays: SVector
using FileWatching.Pidfile: mkpidlock
include("simulation_sampling.jl")

dir = @__DIR__
VERSION == v"1.10.14" || error("Use Julia 1.10.14 for this study")
output = mkpath(get(ENV, "STUDY_OUTPUT", joinpath(dir, "simulation_results_median_lts")))
store_name = joinpath(output, "method_res_$(task_id).jld2")
task_lock = mkpidlock(store_name * ".pid"; wait = false)
atexit(() -> close(task_lock))
isfile(store_name) && exit(0)



n = 10_000
n1 = 1_000 #alternative proportion
K = 12
α_bh = 0.1
α_pval = 0.01



seeds = 1:100



seed = seeds[task_id]
effect_size = 1.5

σ = 1.0
dbn_uncentered = Exponential(1.0) 
dbn = dbn_uncentered - median(dbn_uncentered)



Random.seed!(1)
Zs_mat_init =  rand(dbn, n, K)
Hs = sample(1:n,n1, replace=false)
for i in Base.OneTo(seed)
    Zs_mat_init .= rand(dbn, n, K)
    Hs .= sample(1:n,n1, replace=false)
end
Hs_bool = falses(n)
Hs_bool[Hs] .= true
μs = zeros(n)
μs[Hs_bool] .= effect_size ./ sqrt(K)
Zs_mat = Zs_mat_init .+ μs

iidsamples = EmpirikosBNP.IIDSample.(collect.(eachrow(Zs_mat)))
mu_hats = mean.(getfield.(iidsamples, :Z))
median_hats = median.(getfield.(iidsamples, :Z))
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

function _pval_custom2(config_sample, z, σ, realized_pt; rtol=0.01)
    # Scale the Polya tree by σ
    scaled_pt = realized_pt * σ  #/ std(realized_pt)=1
    
    # Define density function
    t_density(t) = exp(ULogarithmic, logpdf(scaled_pt, config_sample, t))
    
    lb =  -median(dbn_uncentered) - minimum(config_sample.configuration) 

    # Normalize
    norm_const = QuadGK.quadgk(t_density, lb, Inf; rtol=rtol)[1]
    
    # Normalized density
    normalized_density(t) = t_density(t) / norm_const   
    
    # Two-tailed p-value
    p_upper = QuadGK.quadgk(normalized_density, abs(z), Inf; rtol=rtol)[1]
    p_lower = QuadGK.quadgk(normalized_density, lb, -abs(z); rtol=rtol)[1]
    min(Float64(p_upper + p_lower), 1.0)
end


ttests = OneSampleTTest.(response.(iidsamples))
ttest_pvals = pvalue.(ttests)

sign_tests = SignTest.(response.(iidsamples))
sign_pvals = min.(pvalue.(sign_tests), 1)

Ss = Empirikos.ScaledChiSquareSample.(vars, nobs.(iidsamples) .- 1)
config_samples = EmpirikosBNP.ConfigurationSample.(iidsamples)
# Keep the existing sufficient statistics when changing configuration storage.
config_samples = map(config_samples) do sample
    EmpirikosBNP.ConfigurationSample(SVector{K}(sample.configuration), sample.S², sample.Z̄)
end


settings = (; task_id, n, K, burnin = 100_000, retained = 100_000, chunk = 1_000,
    initial_sd = 0.5, variance_multiplier = 50, imputation_center = :tree_mean,
    rb_thin = 100, rb_cutoff = 0.1)
chain = parse(Int, get(ENV, "CHAIN", "0"))  # CHAIN > 0: further independent chains on the same data
Random.seed!(72000 + task_id + 100_000 * chain)
neal2 = EmpirikosBNP.NealAlgorithm2(Ss; α_dist = Gamma(2, 2))
neal2, dp_windows = compact_chain!(neal2, mu_hats, settings, output, "normal_dp_$task_id")
neal2_pvals = dp_windows.full


pt = PolyaTreeDistribution(base=TDist(8)/std(TDist(8)), 
    J=8, α=1.0, 
    ρ = EmpirikosBNP.PTFun(;inner_multiplier=20.0, inner_power=2, 
        boundary_multiplier=0.1, boundary_power=0, symmetric = false),  #  ρ = (j,k) -> k == 2^(j-1) ? 0.5 : 20*j^2,
    symmetrized=false,
    median_centered=true)


Random.seed!(73000 + task_id + 100_000 * chain)
neal8polya = EmpirikosBNP.NealAlgorithm8Polya(config_samples; base_polya=pt, neal_cp=deepcopy(neal2))
EmpirikosBNP.start_at_normal!(neal8polya, settings.initial_sd)
density_path = seed == 1 ? joinpath(output, "density_$task_id.bin") : nothing
density_grid = -2:0.01:5
# As in EmpirikosBNP._pval_fun_median: count the draws with |Z̄ᵢ⁽ᵇ⁾ - μ̂ᵢ + medianᵢ| >= |medianᵢ|.
_, polya_windows, polya_draws = compact_chain!(neal8polya, median_hats, settings, output, "polya_$task_id";
    density_path, density_grid, shift = median_hats .- mu_hats)
neal_polya_pvals = polya_windows.full

config_samples_median = EmpirikosBNP._median_config.(config_samples, mu_hats, median_hats)
rb_units = findall(neal_polya_pvals .<= settings.rb_cutoff)
neal_polya_rb_pvals = copy(neal_polya_pvals)
neal_polya_rb_pvals[rb_units] = rb_pvals(polya_draws, pt, config_samples_median, median_hats, rb_units)
oracle_pvals = _pval_custom2.(config_samples_median, median_hats, 1.0, Ref(dbn); rtol=1e-3)









results = (
    ttest = evaluate_pvals(Hs_bool, ttest_pvals),
    sign = evaluate_pvals(Hs_bool, sign_pvals),
    neal2 = evaluate_pvals(Hs_bool, neal2_pvals),
    neal_polya = evaluate_pvals(Hs_bool, neal_polya_pvals),
    neal_polya_rb = evaluate_pvals(Hs_bool, neal_polya_rb_pvals),
    oracle = evaluate_pvals(Hs_bool, oracle_pvals)
)

jldsave(
    store_name * ".next";
    results = results,
    pvalues = (; ttest = ttest_pvals, sign = sign_pvals, oracle = oracle_pvals,
        neal2 = neal2_pvals, neal_polya = neal_polya_pvals, neal_polya_rb = neal_polya_rb_pvals),
    rb_units,
    pb_windows = (; neal2 = dp_windows, neal_polya = polya_windows),
    Hs_bool, settings, julia_version = VERSION,
    tree_bands = seed == 1 ? density_bands(density_path, settings.retained; grid = density_grid) : nothing,
    seed = seed,
    dbn_uncentered = dbn_uncentered,
    dbn = dbn,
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
