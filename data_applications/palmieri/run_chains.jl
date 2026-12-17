using Pkg
const PALMIERI = @__DIR__
const PAPER_ROOT = normpath(joinpath(PALMIERI, "../.."))
const FLIP_SIGNS = "--flip" in ARGS
# run_chains.jl CHAIN RETAINED; rerunning resumes, a larger RETAINED extends the Polya chain.
const CHAIN, RETAINED = parse.(Int, filter(!startswith("--"), ARGS))
const RUN_DIR = joinpath(PALMIERI, "output", "chains_202612" * (FLIP_SIGNS ? "_flip" : ""), "chain_$CHAIN")
const RUN_ENV = joinpath(RUN_DIR, "env")
Pkg.activate(isfile(joinpath(RUN_ENV, "Manifest.toml")) ? RUN_ENV : PAPER_ROOT)

using EmpirikosBNP, Empirikos, Distributions, StatsBase, Statistics, Random
using CSV, DataFrames, StaticArrays, JLD2, MultipleTesting, HypothesisTests
using SHA, LinearAlgebra
using FileWatching.Pidfile: mkpidlock

const E = EmpirikosBNP
const INITIAL_SD = parse(Float64, get(ENV, "INITIAL_SD", "0.5"))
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
    source = joinpath(PALMIERI, "palmieri_pairwise.csv")
    table = CSV.read(source, DataFrame)
    differences = Matrix{Float64}(table[:, 4:end])
    @assert size(differences) == (16_125, 12)
    @assert all(isfinite, differences)
    sign_flips, flip_seed, flip_source = nothing, nothing, nothing
    if flip
        # The signs drawn by setup_and_burnin.jl --flip; the SHA is that of the October flipped run.
        flip_seed, flip_source = 1, "setup_and_burnin.jl"
        sign_flips = 2 .* rand(Xoshiro(flip_seed), Bernoulli(0.5), size(differences)) .- 1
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
        sign_flips, flip_seed, flip_source)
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

function restore_tree(prior, draws, i)
    layers = [copy(draws.branches[(2^j - 1):(2^(j + 1) - 2), i]) for j in 1:prior.J]
    LocationScale(draws.locations[i], draws.scales[i], E.PolyaTree(prior, layers))
end

# The large fit! result is confined to this call and released before GC.gc().
function retained_batch!(gc, observed, folder, first_draw, n, p_sum, events)
    result = fit!(gc, false; burnin = 0, samples = n)
    polya = gc isa E.NealAlgorithm8Polya
    last_draw = first_draw + n - 1
    trace = [trace_row(first_draw + j - 1, result.components[j], result.log_αs[j],
        length(observed); tree = polya ? result.realized_pts[j] : nothing) for j in 1:n]
    keep = [j for j in 1:n if (first_draw + j - 1) % THIN == 0]  # all sweeps enter p-values
    assignments = Matrix{Int32}(result.assignments[:, keep])
    component_variances = [getproperty.(cs, :param) for cs in result.components[keep]]
    common = (; first_draw, last_draw, draws = first_draw .+ keep .- 1, assignments,
        component_variances, log_alphas = result.log_αs[keep], trace)
    if polya
        indicators = abs.(result.Zs_mat) .>= abs.(observed)
        events .+= vec(sum(indicators; dims = 2))
        atomic_save(joinpath(folder, "draws_$(last_draw).jld2"); common...,
            trees = compact_trees(result.realized_pts[keep]), zbars = result.Zs_mat[:, keep])
    else
        chunk_pvalues = E._pval_fun(result, observed .* sqrt(12))
        p_sum .+= n .* chunk_pvalues
        atomic_save(joinpath(folder, "draws_$(last_draw).jld2"); common..., chunk_pvalues)
    end
    CSV.write(joinpath(folder, "retained_$(last_draw).csv"), trace)
    nothing
end

function write_pvalues(folder, p, completed)
    q = adjust(p, BenjaminiHochberg())
    CSV.write(joinpath(folder, "pvalues.csv"),
        (; row = eachindex(p), pvalue = p, bh_adjusted = q))
    CSV.write(joinpath(folder, "summary.csv"), [(; retained = completed,
        p_le_0001 = count(<=(0.001), p), bh_005 = count(<=(0.05), q),
        bh_010 = count(<=(0.1), q))])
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
        saved = nothing
    else
        atomic_save(joinpath(folder, "initial.jld2"); gc, rng = copy(Random.default_rng()))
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
            trace = map(1:n) do j
                sample!(gc)
                trace_row(completed + j, gc.components, gc.logα, length(observed);
                    tree = polya ? gc.vp.realized_pt : nothing)
            end
            completed += n
            CSV.write(joinpath(folder, "burnin_$(completed).csv"), trace)
            save_checkpoint(folder, gc, phase, completed, p_sum, events, elapsed())
            GC.gc()
            report()
        end
        atomic_save(joinpath(folder, "burnin_final.jld2"); gc, rng = copy(Random.default_rng()))
        phase, completed = "retained", 0
        save_checkpoint(folder, gc, phase, completed, p_sum, events, elapsed())
    end
    while completed < retained
        n = min(batch, retained - completed)
        retained_batch!(gc, observed, folder, completed + 1, n, p_sum, events)
        completed += n
        save_checkpoint(folder, gc, phase, completed, p_sum, events, elapsed())
        p = polya ? (1 .+ events) ./ (completed + 1) : p_sum ./ completed
        write_pvalues(folder, p, completed)
        GC.gc()
        report()
    end
    p = polya ? (1 .+ events) ./ (completed + 1) : p_sum ./ completed
    write_pvalues(folder, p, completed)
    atomic_save(joinpath(folder, "final.jld2"); gc, pvalues = p, completed,
        seconds = elapsed(), rng = copy(Random.default_rng()))
    gc
end

function prepare()
    @assert VERSION == v"1.10.14" && INITIAL_SD > 0
    d = palmieri_data()
    mkpath(RUN_ENV)
    sources = readdir(joinpath(pkgdir(E), "src"); join=true)
    revision = bytes2hex(sha256(join(read(f, String) for f in sources if endswith(f, ".jl"))))
    for file in ("Project.toml", "Manifest.toml")
        destination = joinpath(RUN_ENV, file)
        isfile(destination) || cp(joinpath(PAPER_ROOT, file), destination)
    end
    settings = (; revision, julia_version = string(VERSION), initial_sd = INITIAL_SD, variance_multiplier = 50,
        burnin = BURNIN, dp_retained = DP_RETAINED, thin = THIN, batch = BATCH, chain = CHAIN,
        alpha_shape_scale = (2.0, 2.0), dp_seed = 1000CHAIN + 1, polya_seed = 1000CHAIN + 2,
        flip_enabled = FLIP_SIGNS, data_sha256 = d.sha256)
    if FLIP_SIGNS
        settings = merge(settings, (; flip_seed = d.flip_seed,
            sign_flips_sha256 = bytes2hex(sha256(vec(UInt8.(d.sign_flips .== 1))))))
    end
    design = joinpath(RUN_DIR, "design.jld2")
    if isfile(design)
        @assert load(design, "settings") == settings "Existing run has different settings"
    else
        @assert !isfile(joinpath(RUN_DIR, "polya", "checkpoint.jld2"))
        atomic_save(design; settings, data = d, base_polya = tree_prior(),
            package_path = pathof(E), runner_source = read(@__FILE__, String))
    end
    d
end

function reuse_normal!(source, d)
    folder = joinpath(RUN_DIR, "normal_dp")
    isdir(folder) && return
    old = joinpath(source, "chain_$CHAIN")
    settings = load(joinpath(old, "design.jld2"), "settings")
    @assert settings.chain == CHAIN && settings.dp_seed == 1000CHAIN + 1
    @assert settings.data_sha256 == d.sha256 && settings.flip_enabled == FLIP_SIGNS
    FLIP_SIGNS && @assert settings.sign_flips_sha256 == bytes2hex(sha256(vec(UInt8.(d.sign_flips .== 1))))
    @assert settings.burnin == BURNIN && settings.dp_retained == DP_RETAINED
    @assert settings.batch == BATCH && settings.thin == THIN && settings.alpha_shape_scale == (2.0, 2.0)
    normal = joinpath(old, "normal_dp")
    phase, n, dp = load(joinpath(normal, "checkpoint.jld2"), "phase", "completed", "gc")
    @assert phase == "retained" && n == DP_RETAINED && dp.data == d.ss
    @assert all(isfile(joinpath(normal, "draws_$b.jld2")) for b in BATCH:BATCH:n)
    mktempdir(RUN_DIR) do tmp
        cp(normal, joinpath(tmp, "normal_dp"))
        mv(joinpath(tmp, "normal_dp"), folder)
    end
    println("Copied completed Normal PB fit from $normal")
end

function main()
    @assert Threads.nthreads() == 1
    BLAS.set_num_threads(1)
    mkpath(RUN_DIR)
    mkpidlock(joinpath(RUN_DIR, "run.pid"); wait = false) do
        d = prepare()
        haskey(ENV, "NORMAL_FROM") && reuse_normal!(ENV["NORMAL_FROM"], d)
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

if abspath(PROGRAM_FILE) == @__FILE__
    all(arg -> arg in ("--prepare", "--flip") || all(isdigit, arg), ARGS) ||
        error("Usage: run_chains.jl CHAIN RETAINED [--flip] [--prepare]")
    if "--prepare" in ARGS
        prepare()
    else
        main()
    end
end
