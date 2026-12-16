using Empirikos, EmpirikosBNP
using StaticArrays: SVector
include("simulation_sampling.jl")

VERSION == v"1.10.14" || error("Use Julia 1.10.14 for this study")
example, output = ARGS[1], ARGS[4]
chain, total = parse.(Int, ARGS[2:3])
@assert example in ("gaussian", "median") && chain >= 0 && total > 0
is_median = example == "median"
n, K = 10_000, 12

# Same first replicate as in simulation.jl (task 6) and simulation_median.jl (task 1).
function replicate()
    d = is_median ? Exponential() - median(Exponential()) : PGeneralizedGaussian(0, 1, 2.0)
    Z = rand(is_median ? d : d / std(d), n, K)
    Hs = sample(1:n, 1_000, replace=false)
    Z[Hs, :] .+= (is_median ? 1.5 : 2.5) / sqrt(K)
    is_median ? Z : Z .* sqrt.(rand(Uniform(0.5, 2.0), n))
end

Random.seed!(1)
replicate() # initial draw before the loop over seeds
Z = replicate()
iid = EmpirikosBNP.IIDSample.(collect.(eachrow(Z)))
mu_hats = mean.(eachrow(Z))
Ss = ScaledChiSquareSample.(var.(eachrow(Z)), K - 1)
configs = map(EmpirikosBNP.ConfigurationSample.(iid)) do x
    EmpirikosBNP.ConfigurationSample(SVector{K}(x.configuration), x.S², x.Z̄)
end

seed = (is_median ? 1 : 6) + 100_000 * chain
p = (; example, seed, n, K, burnin = 100_000, retained = 100_000, chunk = 1_000)
Random.seed!(72000 + seed)
dp = EmpirikosBNP.NealAlgorithm2(Ss; α_dist = Gamma(2, 2))
dp, _, _ = compact_chain!(dp, mu_hats, p, output, "normal_dp")

base = TDist(8) / std(TDist(8))
pt = PolyaTreeDistribution(base = is_median ? base : Empirikos.fold(base), J = 8, α = 1.0,
    ρ = EmpirikosBNP.PTFun(; inner_multiplier = 20.0, inner_power = 2,
        boundary_multiplier = 0.1, boundary_power = 0, symmetric = !is_median),
    symmetrized = !is_median, median_centered = is_median)
Random.seed!(73000 + seed)
gc = EmpirikosBNP.NealAlgorithm8Polya(configs; base_polya = pt, neal_cp = dp)
if is_median
    tree = EmpirikosBNP.PolyaTree(pt, [fill!(copy(θ), 0.5) for θ in gc.vp.realized_pt.ρ.θs])
    gc.vp.realized_pt = tree / std(tree)
    foreach(x -> x.Z̄ = 0.0, gc.data)
end

# Save every sweep in blocks of 100,000. Choose the burn-in when analyzing the chains.
observed = is_median ? median.(eachrow(Z)) : mu_hats
grid = is_median ? (-2:0.01:5) : (0:0.01:4)
for start in 0:p.retained:(total - 1)
    block = (; p..., burnin = 0, start)
    is_median || (block = (; block..., rb_thin = 100))
    global gc, _, _ = compact_chain!(gc, observed, block, output, "polya_$start";
        shift = observed .- mu_hats, density_grid = grid,
        density_path = joinpath(output, "density_$start.bin"),
        until = min(p.retained, total - start))
end
