include("run.jl")
using Test

@testset "Data and laptop-cache identity" begin
    d, pb = load_seed1(protocol(1))
    generated = generate_data(protocol(1))
    @test generated.z == d.z
    @test generated.alternative == d.alternative
    @test generated.sigmas == d.sigmas
    @test protocol(50).task_id == 500
    @test count(adjust(pb[:neal2].full, BenjaminiHochberg()) .<= 0.1) == 308
    @test count(adjust(pb[:neal_polya].full, BenjaminiHochberg()) .<= 0.1) == 310
end

@testset "Batching and disk restart preserve the native sampler" begin
    p = protocol(2; n = 80, n1 = 8, burnin = 3, retained = 8, chunk = 2)
    d = generate_data(p)
    dp = E.NealAlgorithm2(d.ss; α_dist = Gamma(2, 2.0))
    polya = E.NealAlgorithm8Polya(deepcopy(d.configs); base_polya = original_tree_prior(), neal_cp = deepcopy(dp))
    for (method, initial) in ((:neal2, dp), (:neal_polya, polya))
        Random.seed!(93101)
        reference = fit!(deepcopy(initial), false; burnin = p.burnin, samples = p.retained)
        next_rng = rand(10)
        mktempdir() do folder
            Random.seed!(93101)
            sample_chain!(deepcopy(initial), d, p, folder; stop_after = 4)
            @test !isfile(joinpath(folder, "final.jld2"))
            rand(100)
            resumed = sample_chain!(deepcopy(initial), d, p, folder)
            @test rand(10) == next_rng
            @test resumed.assignments == reference.gc.assignments
            @test resumed.logα == reference.gc.logα
            @test getproperty.(resumed.components, :param) == getproperty.(reference.gc.components, :param)
            windows = pb_windows(folder, p, method)
            if method == :neal2
                @test windows.full ≈ E._pval_fun(reference, d.observed .* sqrt(12)) atol = 1e-14
            else
                @test windows.full == E._pval_fun(reference, d.observed)
                @test windows.first == (1 .+ vec(sum(abs.(reference.Zs_mat[:, 1:4]) .>= abs.(d.observed); dims = 2))) ./ 5
                @test windows.last == (1 .+ vec(sum(abs.(reference.Zs_mat[:, 5:8]) .>= abs.(d.observed); dims = 2))) ./ 5
                @test resumed.vp.realized_pt.ρ.θs == reference.gc.vp.realized_pt.ρ.θs
                @test getproperty.(resumed.data, :Z̄) == getproperty.(reference.gc.data, :Z̄)
            end
            sample_chain!(deepcopy(initial), d, p, folder)
            @test rand(10) == next_rng
        end
    end
end

@testset "Seven-method end-to-end smoke and completed-result skip" begin
    p = protocol(2; n = 200, n1 = 20, burnin = 3, retained = 8, chunk = 2)
    mktempdir() do output
        run_pilot(p, output; reuse_seed1 = false)
        path = joinpath(output, "method_res_20.jld2")
        saved = load(path)
        @test keys(saved["results"]) == METHODS
        @test !saved["reused_laptop_pb"]
        @test Set(keys(saved["decisions"])) == Set(METHODS)
        @test all(x -> 0 <= x.FDP_BH <= 1 && 0 <= x.Power_BH <= 1, values(saved["results"]))
        digest = bytes2hex(open(sha256, path))
        run_pilot(p, output; reuse_seed1 = false)
        @test bytes2hex(open(sha256, path)) == digest
    end
end

module Aggregation
include("aggregate.jl")
end

@testset "Aggregation averages FDPs, and rejects missing replicates" begin
    mktempdir() do output
        @test_throws ErrorException Aggregation.aggregate(output; seeds = 1:2)
        alternative = falses(10_000)
        alternative[9001:end] .= true
        for seed in 1:2
            pv = fill(0.9, 10_000)
            pv[1] = 0
            seed == 2 && (pv[9001:9009] .= 0)
            m = pvalue_metrics(alternative, pv)
            results = NamedTuple{METHODS}(ntuple(_ -> m, length(METHODS)))
            pvalues = (; ttest = pv, neal2 = pv, neal_polya = pv, oracle = pv, epb = pv)
            pb = Dict(method => (; full = pv, first = pv, last = pv) for method in (:neal2, :neal_polya))
            atomic_save(joinpath(output, "method_res_$(10seed).jld2"); protocol = protocol(seed),
                results, pvalues, alternative, pb_windows = pb)
        end
        Aggregation.aggregate(output; seeds = 1:2)
        rows = CSV.File(joinpath(output, "summary.csv"))
        row = only(filter(r -> r.method == "neal_polya" && r.window == "all_100k" && r.metric == "FDP", collect(rows)))
        @test row.estimate == 0.55
        @test row.mcse ≈ 0.45
        @test row.replicates == 2
    end
end
