const ROOT = normpath(joinpath(@__DIR__, "../.."))
using Pkg
Pkg.activate(ROOT)
using EmpirikosBNP, Empirikos, Distributions, StatsBase, Statistics, Random
using StaticArrays, JLD2, CSV, MultipleTesting
using DataFrames, HypothesisTests, SHA, TOML, LinearAlgebra
using FileWatching.Pidfile: mkpidlock

const E = EmpirikosBNP
const REVISION = "efb9c4644b39f7d5587570069ed1decf54cbb38c"
const METHODS = (:ttest, :neal2, :neal_polya, :oracle, :sens_general, :sens_gaussian, :epb)
const THRESHOLDS = (0.001, 0.002, 0.003, 0.005, 0.01)
const CACHE = joinpath(@__DIR__, "cache/seed_1.jld2")

original_tree_prior() = PolyaTreeDistribution(
    base = Empirikos.fold(TDist(8) / std(TDist(8))), J = 8, α = 1.0,
    ρ = E.PTFun(; inner_multiplier = 20.0, inner_power = 2,
        boundary_multiplier = 0.1, boundary_power = 0, symmetric = true),
    symmetrized = true, median_centered = false)

function protocol(seed; scenario = 10, n = 10_000, n1 = 1000, burnin = 100_000, retained = 100_000, chunk = 1000)
    1 <= seed <= 100 || error("Study seeds are 1:100")
    1 <= scenario <= 10 || error("Study scenarios are 1:10")
    retained % (2 * chunk) == 0 || error("Each retained half must contain whole batches")
    task_id = 10 * (seed - 1) + scenario
    shape = (1.0, 1.5, 2.0, 2.5, 3.0)[cld(scenario, 2)]
    variance_limits = isodd(scenario) ? (1.0, 1.0) : (0.5, 2.0)
    (; seed, task_id, n, n1, K = 12, shape, effect_size = 2.5,
        variance_limits, alpha_shape_scale = (2.0, 2.0),
        tree_depth = 8, tree_inner = (20.0, 2), tree_boundary = (0.1, 0),
        tree_base_df = 8, burnin, retained, chunk, bh_level = 0.1, oracle_rtol = 0.01,
        dp_seed = 72000 + task_id, polya_seed = 73000 + task_id,
        sens_general_seed = 81000 + task_id, sens_gaussian_seed = 82000 + task_id,
        revision = REVISION)
end

variance_distribution(p) = p.variance_limits[1] == p.variance_limits[2] ?
    Dirac(p.variance_limits[1]) : Uniform(p.variance_limits...)

function verify_environment()
    VERSION == v"1.10.12" || error("Use Julia 1.10.12 to match the laptop runs; found $VERSION")
    m = TOML.parsefile(joinpath(ROOT, "Manifest.toml"))
    only(m["deps"]["EmpirikosBNP"])["repo-rev"] == REVISION || error("Unexpected EmpirikosBNP revision")
    Threads.nthreads() == 1 || error("Use --threads=1")
    BLAS.set_num_threads(1)
end

data_digest(z) = bytes2hex(sha256(reinterpret(UInt8, vec(z))))

function atomic_save(path; fields...)
    mkpath(dirname(path))
    temporary = path * ".next"
    jldsave(temporary; fields...)
    mv(temporary, path; force = true)
end

function prepare_data(z, mus, sigmas, alternative)
    iid = E.IIDSample.(collect.(eachrow(z)))
    observed = mean.(getproperty.(iid, :Z))
    ss = ScaledChiSquareSample.(var.(getproperty.(iid, :Z)), 11)
    configs = map(E.ConfigurationSample.(iid)) do x
        E.ConfigurationSample(SVector{12}(x.configuration), x.S², x.Z̄)
    end
    (; z, mus, sigmas, alternative, observed, ss, configs)
end

# Preserve simulation.jl's original RNG stream, including its discarded first block.
function generate_data(p)
    truth = PGeneralizedGaussian(0, 1, p.shape) / std(PGeneralizedGaussian(0, 1, p.shape))
    Random.seed!(1)
    noise = rand(truth, p.n, p.K)
    alternatives = sample(1:p.n, p.n1; replace = false)
    variances = rand(variance_distribution(p), p.n)
    for _ in 1:p.seed
        noise .= rand(truth, p.n, p.K)
        alternatives .= sample(1:p.n, p.n1; replace = false)
        variances .= rand(variance_distribution(p), p.n)
    end
    alternative = falses(p.n)
    alternative[alternatives] .= true
    mus = zeros(p.n)
    mus[alternative] .= p.effect_size / sqrt(p.K)
    sigmas = sqrt.(variances)
    prepare_data((noise .+ mus) .* sigmas, mus, sigmas, alternative)
end

function load_seed1(p; path = CACHE)
    isfile(path) || error("Missing laptop cache: $path")
    saved = load(path)
    saved["protocol"] == p || error("Laptop cache does not match requested protocol")
    d = prepare_data(saved["z"], saved["mus"], saved["sigmas"], saved["alternative"])
    data_digest(d.z) == saved["data_digest"] || error("Laptop data checksum mismatch")
    d, saved["pb"]
end

function rejection_metrics(alternative, rejected)
    @assert length(alternative) == length(rejected)
    discoveries = count(rejected)
    false_discoveries = count(rejected .& .!alternative)
    (; FDP_BH = false_discoveries / max(discoveries, 1),
        Power_BH = count(rejected .& alternative) / count(alternative),
        discoveries_BH = discoveries, false_discoveries_BH = false_discoveries)
end

function pvalue_metrics(alternative, pvalues)
    @assert length(pvalues) == length(alternative)
    @assert all(x -> isfinite(x) && 0 <= x <= 1, pvalues)
    rejected = adjust(pvalues, BenjaminiHochberg()) .<= 0.1
    (; Uniformity_Pval = mean(pvalues[.!alternative] .<= 0.01),
        Power_Pval = mean(pvalues[alternative] .<= 0.01),
        discoveries_Pval = count(<=(0.01), pvalues), rejection_metrics(alternative, rejected)...)
end

function pb_windows(folder, p, sampler; laptop = false)
    full = laptop ? collect(CSV.File(joinpath(folder, "pvalues.csv")).pvalue) : load(joinpath(folder, "final.jld2"), "pvalues")
    first_sum, last_sum = zeros(p.n), zeros(p.n)
    for last in p.chunk:p.chunk:p.retained
        target = last <= p.retained ÷ 2 ? first_sum : last_sum
        if !laptop
            values, first_draw, last_draw = load(joinpath(folder, "contribution_$last.jld2"),
                "values", "first_draw", "last_draw")
            @assert (first_draw, last_draw) == (last - p.chunk + 1, last)
            target .+= values
        elseif sampler == :neal2
            values = load(joinpath(folder, "pvalues_$last.jld2"), "chunk_pvalues")
            target .+= p.chunk .* values
        else
            indicators, first_draw, last_draw = load(joinpath(folder, "draws_$last.jld2"),
                "indicators", "first_draw", "last_draw")
            @assert (first_draw, last_draw) == (last - p.chunk + 1, last)
            target .+= vec(sum(indicators; dims = 2))
        end
    end
    if sampler == :neal2
        @assert full ≈ (first_sum + last_sum) / p.retained rtol = 1e-12 atol = 1e-14
        first, last = first_sum / (p.retained ÷ 2), last_sum / (p.retained ÷ 2)
    else
        @assert full == (1 .+ first_sum + last_sum) ./ (p.retained + 1)
        first, last = (1 .+ first_sum) ./ (p.retained ÷ 2 + 1), (1 .+ last_sum) ./ (p.retained ÷ 2 + 1)
    end
    (; full, first, last)
end
