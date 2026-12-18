# Simulation for inference with a noisy estimate of bias (Section 4.3).
#
#   julia --project=. noisy_bias/simulation.jl TASK_ID
#
# TASK_ID ∈ 1:500 indexes (γ, seed) with γ varying fastest. Results are written to
# noisy_bias/results/bias_TASK_ID.jld2 (or to $NOISY_BIAS_OUTPUT if set). For a quick check,
# NOISY_BIAS_SWEEPS=1000 shortens both the burn-in and the retained MCMC sweeps.

task_id = parse(Int, ARGS[1])

using JLD2
include(joinpath(@__DIR__, "methods.jl"))

VERSION == v"1.10.14" || error("Use Julia 1.10.14 for this study")

const G = MixtureModel([Normal(0, 0.2), Normal(0.8, 0.2)], [0.7, 0.3])
const γs = (0.92, 0.96, 0.98, 0.99, 0.995)   # 1 - γ = 0.08, 0.04, 0.02, 0.01, 0.005
const seeds = 1:100
const n, π1, μ_alt = 10_000, 0.1, 1.25
const sweeps = parse(Int, get(ENV, "NOISY_BIAS_SWEEPS", "100000"))
const burnin, samples = sweeps, sweeps

γ, seed = collect(Iterators.product(γs, seeds))[task_id]
output = mkpath(get(ENV, "NOISY_BIAS_OUTPUT", joinpath(@__DIR__, "results")))
store = joinpath(output, "bias_$(task_id).jld2")
isfile(store) && exit(0)

d = simulate(Xoshiro(10_000 + seed), G, γ; n, π1, μ_alt)

pvalues = Dict{Symbol,Vector{Float64}}()
timings = Dict{Symbol,Float64}()
diagnostics = Dict{Symbol,Any}()

pvalues[:oracle_b] = twosided_tail.(d.Y1, d.b, d.σ1^2)    # true b_i (as the Oracle of Section 6)
pvalues[:oracle_G] = pb_pvalues(G, d.Y1, d.Y0, d.σ1)       # true G
pvalues[:sham] = sham_pvalues(d.Y1, d.Y0, d.σ1)
pvalues[:normal_eb] = pb_pvalues(normal_eb_prior(d.Y0), d.Y1, d.Y0, d.σ1)
pvalues[:normal_hb] = normal_hb_pvalues(d.Y1, d.Y0, d.σ1)
timings[:npmle] = @elapsed pvalues[:npmle] = pb_pvalues(npmle_prior(d.Y0), d.Y1, d.Y0, d.σ1)

for (j, model) in enumerate((:dp, :dpgm))
    timings[model] = @elapsed fit = bnp_pvalues(d.Y1, d.Y0, d.σ1; model, burnin, samples,
                                                seed = 20_000 + 10seed + j)
    pvalues[model] = fit.pvalues
    diagnostics[model] = (; fit.nclusters, fit.As)
end

results = Dict(method => evaluate(p, d.is_alt) for (method, p) in pvalues)

jldsave(store * ".next"; results, pvalues, data = (; d.Y0, d.Y1, d.b), is_alt = d.is_alt,
        diagnostics, timings, γ, σ1 = d.σ1, seed, G, n, π1, μ_alt, burnin, samples, npmle_spacing,
        task_id, julia_version = VERSION)
mv(store * ".next", store)
