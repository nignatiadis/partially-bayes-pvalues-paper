include("sampling.jl")
using Empirikos, DataFrames
using Test

@testset "Compact storage and checkpoint replay on Julia LTS" begin
    Random.seed!(1)
    p = (; n = 80, K = 12, burnin = 3, retained = 8, chunk = 2, rb_thin = 2)
    iid = EmpirikosBNP.IIDSample.([randn(p.K) for _ in 1:p.n])
    observed = mean.(getproperty.(iid, :Z))
    ss = ScaledChiSquareSample.(var.(getproperty.(iid, :Z)), p.K - 1)
    dp = EmpirikosBNP.NealAlgorithm2(ss; α_dist = Gamma(2, 2))
    prior = PolyaTreeDistribution(base = Empirikos.fold(TDist(8)/std(TDist(8))), J = 3,
        ρ = EmpirikosBNP.PTFun(; inner_multiplier = 20.0, inner_power = 2,
            boundary_multiplier = 0.1, boundary_power = 0, symmetric = true),
        symmetrized = true, median_centered = false)
    pt = EmpirikosBNP.NealAlgorithm8Polya(EmpirikosBNP.ConfigurationSample.(iid); base_polya = prior, neal_cp = deepcopy(dp))
    EmpirikosBNP.start_at_normal!(pt, 0.5)
    @test all(iszero(x.Z̄) for x in pt.data)
    @test pt.assignments == dp.assignments && pt.components == dp.components
    @test var(pt.vp.realized_pt) ≈ 1
    edges = [0.0; prior.stored_splits[end]; Inf]
    @test exp.(pt.vp.realized_pt.ρ.log_leaf_probs) ≈ -2 .* diff(ccdf.(Normal(0, 0.5), edges))
    for (name, method, initial) in (("dp", :neal2, dp), ("pt", :neal_polya, pt))
        mktempdir() do dir
            Random.seed!(782)
            reference = fit!(deepcopy(initial), false; burnin = p.burnin, samples = p.retained)
            expected_rng = rand(10)
            expected_full = method == :neal2 ? EmpirikosBNP._pval_fun(reference, observed .* sqrt(p.K)) : EmpirikosBNP._pval_fun(reference, observed)
            Random.seed!(782)
            density_path = method == :neal_polya ? joinpath(dir, "density.bin") : nothing
            compact_chain!(deepcopy(initial), observed, p, dir, name; density_path, until = p.burnin + p.chunk)
            tracepath = joinpath(dir, name * ".csv")
            checkpoint = joinpath(dir, name * ".jld2")
            committed = read(tracepath)
            open(io -> truncate(io, length(committed) - 1), tracepath, "r+")
            @test_throws ErrorException compact_chain!(deepcopy(initial), observed, p, dir, name)
            write(tracepath, committed)
            # Simulate termination mid-row and mid-write of the next checkpoint.
            open(io -> print(io, "retained,3,part"), tracepath, "a")
            write(checkpoint * ".next", "partial JLD2")
            resumed, pvals, rb_draws = compact_chain!(deepcopy(initial), observed, p, dir, name; density_path)
            @test rand(10) == expected_rng
            @test resumed.assignments == reference.gc.assignments
            @test pvals ≈ expected_full atol = 1e-14
            if method == :neal_polya
                units = 1:3:p.n
                @test length(rb_draws) == p.retained ÷ p.rb_thin
                @test rb_pvals(rb_draws, prior, pt.data, observed, units) ≈
                    EmpirikosBNP._rb_pvals(reference, observed, 2:2:p.retained)[units] rtol = 1e-12
            else
                @test isempty(rb_draws)
            end
            trace = CSV.read(joinpath(dir, name * ".csv"), DataFrame)
            @test trace.phase == vcat(fill("warmup", p.burnin), fill("retained", p.retained))
            @test trace.iteration == vcat(1:p.burnin, 1:p.retained)
            @test length(readdir(dir)) == (method == :neal_polya ? 3 : 2)
            if density_path !== nothing
                bands = density_bands(density_path, p.retained)
                draws = hcat([Float64.(pdf.(Ref(t), bands.grid)) for t in reference.realized_pts]...)
                @test bands.lower == [quantile(row, 0.005) for row in eachrow(draws)]
                @test bands.upper == [quantile(row, 0.995) for row in eachrow(draws)]
                @test bands.final == draws[:, end]
            end
            mktempdir() do uninterrupted
                Random.seed!(782)
                _, expected, expected_rb_draws = compact_chain!(deepcopy(initial), observed, p, uninterrupted, name)
                @test rb_draws == expected_rb_draws
                @test pvals == expected
                @test read(tracepath) == read(joinpath(uninterrupted, name * ".csv"))
            end
        end
    end
end

@testset "Median p-values from counts and saved draws" begin
    Random.seed!(2)
    p = (; n = 40, K = 12, burnin = 3, retained = 8, chunk = 2, rb_thin = 2)
    iid = EmpirikosBNP.IIDSample.([randn(p.K) for _ in 1:p.n])
    mu_hats = mean.(getproperty.(iid, :Z))
    median_hats = median.(getproperty.(iid, :Z))
    ss = ScaledChiSquareSample.(var.(getproperty.(iid, :Z)), p.K - 1)
    dp = EmpirikosBNP.NealAlgorithm2(ss; α_dist = Gamma(2, 2))
    prior = PolyaTreeDistribution(base = TDist(8)/std(TDist(8)), J = 3,
        ρ = EmpirikosBNP.PTFun(; inner_multiplier = 20.0, inner_power = 2,
            boundary_multiplier = 0.1, boundary_power = 0, symmetric = false),
        symmetrized = false, median_centered = true)
    pt = EmpirikosBNP.NealAlgorithm8Polya(EmpirikosBNP.ConfigurationSample.(iid); base_polya = prior, neal_cp = dp)
    EmpirikosBNP.start_at_normal!(pt, 0.5)
    @test all(iszero(x.Z̄) for x in pt.data)
    @test var(pt.vp.realized_pt) ≈ 1
    edges = [-Inf; prior.stored_splits[end]; Inf]
    @test exp.(pt.vp.realized_pt.ρ.log_leaf_probs) ≈ diff(cdf.(Normal(0, 0.5), edges))
    Random.seed!(5)
    reference = fit!(deepcopy(pt), false; burnin = p.burnin, samples = p.retained)
    mktempdir() do dir
        Random.seed!(5)
        density_grid = -2:0.5:5
        density_path = joinpath(dir, "density.bin")
        _, pvals, draws = compact_chain!(deepcopy(pt), median_hats, p, dir, "pt";
            density_path, density_grid, shift = median_hats .- mu_hats)
        @test pvals ≈ EmpirikosBNP._pval_fun_median(reference, mu_hats, median_hats) atol = 1e-14
        configs = EmpirikosBNP._median_config.(pt.data, mu_hats, median_hats)
        @test length(draws) == p.retained ÷ p.rb_thin
        @test rb_pvals(draws, prior, configs, median_hats, 1:p.n) ≈
            EmpirikosBNP._pval_fun_median(reference, mu_hats, median_hats;
                method = :integration, draws = 2:2:p.retained) rtol = 1e-12
        bands = density_bands(density_path, p.retained; grid = density_grid)
        @test bands.final == Float64.(pdf.(Ref(reference.realized_pts[end]), density_grid))
    end
end

include("comparisons.jl")
@testset "Location tests" begin
    Z = randn(10, 12)
    signs = hcat(collect.(Iterators.product(ntuple(_ -> (-1, 1), 12)...))...)
    observed = abs.(sum(Z, dims=2))
    @test signflip(Z) == vec(mean(abs.(Z * signs) .>= observed .- 1e-12, dims=2))

    # With known unit variance and normal noise the mean is independent of the residuals.
    normal = (u, t) -> exp(-sum(abs2, u .+ t) / 2)
    @test oracle_pvalue.(eachrow(Z), Ref(normal)) ≈ vec(2 .* ccdf.(Normal(), observed ./ sqrt(12)))

    # For u = 0 the median has a shifted exponential distribution with rate 12.
    @test exponential_oracle((; configuration=zeros(12)), 1.0) ≈ exp(-12*(1 + log(2)))
end
