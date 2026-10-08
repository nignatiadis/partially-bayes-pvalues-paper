include("run.jl")
include("planning.jl")
using Test

@testset "Original study grid and data stream" begin
    grid = collect(Iterators.product((Dirac(1.0), Uniform(0.5, 2.0)),
        (1.0, 1.5, 2.0, 2.5, 3.0), 1:100))
    for task in 1:1000
        variance, shape, seed = grid[task]
        p = task_protocol(task)
        @test (p.task_id, p.seed, p.shape, variance_distribution(p)) == (task, seed, shape, variance)
    end
    @test_throws ErrorException task_protocol(0)
    @test_throws ErrorException task_protocol(1001)
    for scenario in 1:10
        p = protocol(2; scenario, n = 80, n1 = 8)
        variance, shape, seed = grid[p.task_id]
        truth = PGeneralizedGaussian(0, 1, shape) / std(PGeneralizedGaussian(0, 1, shape))
        Random.seed!(1)
        noise = rand(truth, p.n, p.K)
        hs = sample(1:p.n, p.n1; replace = false)
        variances = rand(variance, p.n)
        for _ in 1:seed
            noise .= rand(truth, p.n, p.K)
            hs .= sample(1:p.n, p.n1; replace = false)
            variances .= rand(variance, p.n)
        end
        mu = zeros(p.n)
        mu[hs] .= 2.5 / sqrt(12)
        expected = (noise .+ mu) .* sqrt.(variances)
        generated = generate_data(p)
        @test generated.z == expected
        @test findall(generated.alternative) == sort(hs)
    end
end

@testset "Three laptop caches retain original observations and fits" begin
    expected_rejections = Dict(2 => (237, 499), 6 => (270, 260), 10 => (308, 310))
    for task in (2, 6, 10)
        p = task_protocol(task)
        d, pb = load_seed1(p; path = laptop_cache(task))
        generated = generate_data(p)
        @test generated.z == d.z
        @test generated.alternative == d.alternative
        for (method, count_expected) in zip((:neal2, :neal_polya), expected_rejections[task])
            @test count(adjust(pb[method].full, BenjaminiHochberg()) .<= 0.1) == count_expected
        end
    end
    @test laptop_cache(12) === nothing
end

function synthetic_result(path, p)
    alternative = falses(p.n)
    alternative[1:p.n1] .= true
    pv = fill(0.9, p.n)
    pv[1:10] .= 0.0
    decision = BitVector(adjust(pv, BenjaminiHochberg()) .<= 0.1)
    results = NamedTuple{METHODS}(map(METHODS) do method
        method in (:sens_general, :sens_gaussian) ? rejection_metrics(alternative, decision) :
            pvalue_metrics(alternative, pv)
    end)
    pvalues = (; ttest = pv, neal2 = pv, neal_polya = pv, oracle = pv, epb = pv)
    decisions = Dict(method => decision for method in METHODS)
    pb = Dict(method => (; full = pv, first = pv, last = pv) for method in (:neal2, :neal_polya))
    atomic_save(path; protocol = p, results, alternative, pvalues, decisions, pb_windows = pb)
end

@testset "Import pilot, exclude completed tasks, reject incompatible results" begin
    mktempdir() do root
        pilot, output = joinpath(root, "pilot"), joinpath(root, "full")
        for seed in 1:49
            synthetic_result(joinpath(pilot, "method_res_$(10seed).jld2"), protocol(seed))
        end
        @test_throws Exception prepare_study(pilot, output)
        @test !isdir(output)
        synthetic_result(joinpath(pilot, "method_res_500.jld2"), protocol(50))
        remaining = prepare_study(pilot, output)
        @test remaining == setdiff(1:1000, 10:10:500)
        @test length(remaining) == 950
        @test count(task -> laptop_cache(task) === nothing, remaining) == 948
        @test read(joinpath(pilot, "method_res_10.jld2")) == read(result_path(output, 10))
        synthetic_result(result_path(output, 1), task_protocol(1))
        @test prepare_study(pilot, output) == setdiff(remaining, [1])
        synthetic_result(result_path(output, 1), merge(task_protocol(1), (; revision = "wrong")))
        @test_throws AssertionError prepare_study(pilot, output)
    end
end

@testset "Homoscedastic seven-method smoke and cached-PB path" begin
    mktempdir() do output
        run_task(1, output; n = 200, n1 = 20, burnin = 3, retained = 8, chunk = 2)
        path = result_path(output, 1)
        p = task_protocol(1; n = 200, n1 = 20, burnin = 3, retained = 8, chunk = 2)
        validate_result(path, p)
        @test load(path, "variance_dbn") == Dirac(1.0)
        @test load(path, "protocol").shape == 1.0
        d = generate_data(p)
        pb = load(path, "pb_windows")
        cache = joinpath(output, "test_cache.jld2")
        atomic_save(cache; protocol = p, z = d.z, mus = d.mus, sigmas = d.sigmas,
            alternative = d.alternative, data_digest = data_digest(d.z), pb)
        cached_output = joinpath(output, "cache_check")
        run_pilot(p, cached_output; cache)
        saved = load(joinpath(cached_output, "method_res_1.jld2"))
        @test saved["reused_laptop_pb"]
        @test saved["results"] == load(path, "results")
        @test !isdir(joinpath(cached_output, "chains/seed_1/normal_dp"))
        @test !isdir(joinpath(cached_output, "chains/seed_1/polya"))
    end
end

module FullSummary
include("aggregate.jl")
end

@testset "Full summary keeps scenarios separate and refuses missing tasks" begin
    mktempdir() do output
        @test_throws ErrorException FullSummary.aggregate_study(output; seeds = 1:2)
        for task in 1:20
            synthetic_result(result_path(output, task), task_protocol(task))
        end
        FullSummary.aggregate_study(output; seeds = 1:2)
        table = CSV.read(joinpath(output, "summary.csv"), DataFrame)
        @test sort(unique(table.scenario)) == collect(1:10)
        @test all(==(2), table.replicates)
        @test count((table.window .== "all_100k") .& (table.metric .== "FDP")) == 70
        @test unique(table[table.scenario .== 1, :variance]) == ["homoscedastic"]
        @test unique(table[table.scenario .== 10, :shape]) == [3.0]
    end
end
