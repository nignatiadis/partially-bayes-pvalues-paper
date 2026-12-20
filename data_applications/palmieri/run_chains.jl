using EmpirikosBNP, Empirikos, Distributions, StatsBase, Statistics, Random
using CSV, DataFrames, StaticArrays, JLD2, HypothesisTests
using SHA, LinearAlgebra
using FileWatching.Pidfile: mkpidlock

# The second job resumes each chain after 500,000 retained iterations.
const E = EmpirikosBNP
const CHAIN = parse(Int, ARGS[1])
const RETAINED = parse(Int, ARGS[2])
const FLIP_SIGNS = "--flip" in ARGS
const RUN_DIR = joinpath("runs", FLIP_SIGNS ? "palmieri_flip" : "palmieri", "chain_$CHAIN")
const INITIAL_SD = 0.5
const BURNIN = 100_000
const DP_RETAINED = 100_000
const THIN = 50
const BATCH = 1000

tree_prior() = PolyaTreeDistribution(
    base = Empirikos.fold(TDist(8) / std(TDist(8))), J = 8, α = 1.0,
    ρ = E.PTFun(; inner_multiplier = 20.0, inner_power = 2,
        boundary_multiplier = 0.1, boundary_power = 0, symmetric = true),
    symmetrized = true, median_centered = false)

function palmieri_data(; flip = FLIP_SIGNS)
    source = joinpath(@__DIR__, "palmieri_pairwise.csv")
    table = CSV.read(source, DataFrame)
    differences = Matrix{Float64}(table[:, 4:end])
    @assert size(differences) == (16_125, 12)
    @assert all(isfinite, differences)
    sign_flips = nothing
    if flip
        sign_flips = 2 .* rand(Xoshiro(1), Bernoulli(0.5), size(differences)) .- 1
        @assert bytes2hex(sha256(vec(UInt8.(sign_flips .== 1)))) ==
            "85a4e0dde92bffb8a8ade5ada5d1e58a6b0c8c89a74b43725a7e6e229992282a"
        differences .*= sign_flips
    end
    iid = E.IIDSample.(eachrow(differences))
    observed = mean.(E.iid_samples.(iid))
    ss = ScaledChiSquareSample.(var.(E.iid_samples.(iid)), 11)
    configs = map(E.ConfigurationSample.(iid)) do x
        E.ConfigurationSample(SVector{12}(x.configuration), x.S², x.Z̄)
    end
    ttest_pvals = pvalue.(OneSampleTTest.(eachrow(differences)))
    (; source, sha256 = bytes2hex(open(sha256, source)),
        metadata = table[:, 1:3], differences, observed, ss, configs, ttest_pvals,
        sign_flips)
end

function atomic_save(path; values...)
    temporary = path * ".next"
    jldsave(temporary; values...)
    mv(temporary, path; force = true)
end

function save_checkpoint(folder, gc, phase, completed, p_sum, events, seconds)
    atomic_save(joinpath(folder, "checkpoint.jld2"); gc, phase, completed,
        p_sum, events, seconds, rng = copy(Random.default_rng()))
end

function trace_row(iteration, components, logalpha, n; tree = nothing)
    occupied = filter(!isempty, components)
    (; iteration, clusters = length(occupied), logalpha,
        mean_variance = sum(c.n * c.param for c in occupied) / n,
        raw_tree_variance = tree === nothing ? NaN : inv(tree.σ^2),
        density_0 = tree === nothing ? NaN : pdf(tree, 0.0),
        density_1 = tree === nothing ? NaN : pdf(tree, 1.0),
        density_2 = tree === nothing ? NaN : pdf(tree, 2.0))
end

function compact_trees(trees)
    (; branches = hcat([reduce(vcat, t.ρ.θs) for t in trees]...),
        locations = getproperty.(trees, :μ), scales = getproperty.(trees, :σ))
end

# The large fit! result is confined to this call and released before GC.gc().
function retained_batch!(gc, observed, folder, first_draw, n, p_sum, events)
    result = fit!(gc, false; burnin = 0, samples = n)
    polya = gc isa E.NealAlgorithm8Polya
    last_draw = first_draw + n - 1
    keep = THIN:THIN:n
    assignments = Matrix{Int32}(result.assignments[:, keep])
    component_variances = [getproperty.(cs, :param) for cs in result.components[keep]]
    file = joinpath(folder, "draws_$last_draw.jld2")
    if polya
        events .+= vec(sum(abs.(result.Zs_mat) .>= abs.(observed); dims = 2))
        trace = [trace_row(first_draw + j - 1, result.components[j], result.log_αs[j],
                           length(observed); tree = result.realized_pts[j]) for j in 1:n]
        atomic_save(file; assignments, component_variances, trace,
                    trees = compact_trees(result.realized_pts[keep]))
    else
        p_sum .+= n .* E._pval_fun(result, observed .* sqrt(12))
        atomic_save(file; assignments, component_variances)
    end
    nothing
end

function run_sampler!(gc, observed, folder;
    burnin = BURNIN, retained = RETAINED, batch = BATCH, burnin_batch = 1000)
    mkpath(folder)
    phase, completed, previous_seconds = "burnin", 0, 0.0
    p_sum, events = zeros(length(observed)), zeros(Int, length(observed))
    checkpoint = joinpath(folder, "checkpoint.jld2")
    if isfile(checkpoint)
        saved = load(checkpoint)
        gc = saved["gc"]
        copy!(Random.default_rng(), saved["rng"])
        phase, completed = saved["phase"], saved["completed"]
        p_sum, events, previous_seconds = saved["p_sum"], saved["events"], saved["seconds"]
        @assert completed <= retained
    end
    polya = gc isa E.NealAlgorithm8Polya
    started = time()
    elapsed() = previous_seconds + time() - started
    report() = (println((; sampler = basename(folder), phase, completed,
        seconds = round(elapsed(); digits = 1), clusters = count(!isempty, gc.components),
        gc_live_mb = round(Base.gc_live_bytes() / 2.0^20; digits = 1))); flush(stdout))
    if phase == "burnin"
        while completed < burnin
            n = min(burnin_batch, burnin - completed)
            for _ in 1:n
                sample!(gc)
            end
            completed += n
            save_checkpoint(folder, gc, phase, completed, p_sum, events, elapsed())
            GC.gc()
            report()
        end
        phase, completed = "retained", 0
        save_checkpoint(folder, gc, phase, completed, p_sum, events, elapsed())
    end
    while completed < retained
        n = min(batch, retained - completed)
        retained_batch!(gc, observed, folder, completed + 1, n, p_sum, events)
        completed += n
        save_checkpoint(folder, gc, phase, completed, p_sum, events, elapsed())
        GC.gc()
        report()
    end
    p = polya ? (1 .+ events) ./ (completed + 1) : p_sum ./ completed
    CSV.write(joinpath(folder, "pvalues.csv"), (; row=eachindex(p), pvalue=p))
    gc
end

function prepare()
    @assert VERSION == v"1.10.14" && INITIAL_SD > 0
    d = palmieri_data()
    sources = readdir(joinpath(pkgdir(E), "src"); join=true)
    revision = bytes2hex(sha256(join(read(f, String) for f in sources if endswith(f, ".jl"))))
    settings = (; revision, julia_version = string(VERSION), initial_sd = INITIAL_SD, variance_multiplier = 50,
        burnin = BURNIN, dp_retained = DP_RETAINED, thin = THIN, batch = BATCH, chain = CHAIN,
        alpha_shape_scale = (2.0, 2.0), dp_seed = 1000CHAIN + 1, polya_seed = 1000CHAIN + 2,
        flip_enabled = FLIP_SIGNS, data_sha256 = d.sha256)
    design = joinpath(RUN_DIR, "design.jld2")
    if isfile(design)
        @assert load(design, "settings") == settings "Existing run has different settings"
    else
        @assert !isfile(joinpath(RUN_DIR, "polya", "checkpoint.jld2"))
        atomic_save(design; settings, data = d, base_polya = tree_prior())
    end
    d
end

function main()
    @assert Threads.nthreads() == 1
    BLAS.set_num_threads(1)
    mkpath(RUN_DIR)
    mkpidlock(joinpath(RUN_DIR, "run.pid"); wait = false) do
        d = prepare()
        flush(stdout)
        Random.seed!(1000CHAIN + 1)
        dp = E.NealAlgorithm2(d.ss; α_dist = Gamma(2, 2.0))
        dp = run_sampler!(dp, d.observed, joinpath(RUN_DIR, "normal_dp"); retained = DP_RETAINED)
        Random.seed!(1000CHAIN + 2)
        polya = E.NealAlgorithm8Polya(deepcopy(d.configs);
            base_polya = tree_prior(), neal_cp = deepcopy(dp))
        E.start_at_normal!(polya, INITIAL_SD)
        @assert polya.assignments == dp.assignments
        @assert getproperty.(polya.components, :param) == getproperty.(dp.components, :param)
        @assert polya.logα == dp.logα
        @assert params(polya.α_dist) == (2.0, 2.0)
        println("START POLYA: inherited K=$(count(!isempty, dp.components)); 100k warmup + $RETAINED retained")
        flush(stdout)
        run_sampler!(polya, d.observed, joinpath(RUN_DIR, "polya"))
        println("COMPLETE: $RUN_DIR"); flush(stdout)
    end
end

@assert CHAIN in 1:4 && RETAINED in (500_000, 1_000_000)
main()
