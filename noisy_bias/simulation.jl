# Simulation for inference with a noisy estimate of bias (Section 4.3).
#
#   julia --project=. noisy_bias/simulation.jl TASK_ID [signed]
#
# γ varies fastest. The signed design has four values of γ per seed (tasks 1:400)
# and writes to results/signed/. The original design has five (tasks 1:500).

task_id = parse(Int, ARGS[1])
signed_effects = ARGS[2:end] == ["signed"]
length(ARGS) == 1 || signed_effects || error("Expected TASK_ID [signed]")

using JLD2
include(joinpath(@__DIR__, "methods.jl"))

VERSION == v"1.10.14" || error("Use Julia 1.10.14 for this study")

if signed_effects
    G = MixtureModel([Normal(0, 0.5), Normal(1.6, 0.5)], [0.7, 0.3])
    γs = (0.92, 0.96, 0.98, 0.99)
    μ_alt = 2.0
else
    G = MixtureModel([Normal(0, 0.2), Normal(0.8, 0.2)], [0.7, 0.3])
    γs = (0.92, 0.96, 0.98, 0.99, 0.995)
    μ_alt = 1.25
end
const seeds = 1:100
const n, π1 = 10_000, 0.1
const sweeps = parse(Int, get(ENV, "NOISY_BIAS_SWEEPS", "100000"))
const burnin, samples = sweeps, sweeps

γ, seed = collect(Iterators.product(γs, seeds))[task_id]
output = get(ENV, "NOISY_BIAS_OUTPUT", joinpath(@__DIR__, "results"))
signed_effects && (output = joinpath(output, "signed"))
mkpath(output)
store = joinpath(output, "bias_$(task_id).jld2")
isfile(store) && exit(0)

d = simulate(Xoshiro(10_000 + seed), G, γ; n, π1, μ_alt, signed_effects)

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

jldsave(store * ".next"; results, pvalues, data = (; d.Y0, d.Y1, d.b, d.μ), is_alt = d.is_alt,
        diagnostics, timings, γ, σ1 = d.σ1, seed, G, n, π1, μ_alt, burnin, samples, npmle_spacing,
        task_id, julia_version = VERSION)
mv(store * ".next", store)
