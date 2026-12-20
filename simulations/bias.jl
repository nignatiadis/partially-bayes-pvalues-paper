# Section 6.2. Inference with a noisy estimate of bias.
using JLD2
include("rebiasing.jl")

@assert VERSION == v"1.10.14"
task = parse(Int, only(ARGS))
γ, seed = collect(Iterators.product((0.92, 0.96, 0.98, 0.99), 1:100))[task]
file = joinpath(mkpath("runs/bias"), "$task.jld2")
isfile(file) && exit()

G = MixtureModel([Normal(0, 0.5), Normal(1.6, 0.5)], [0.7, 0.3])
d = simulate(Xoshiro(10_000 + seed), G, γ; n=10_000, π1=0.1, μ_alt=2.0)
Y0, Y1, σ1 = d.Y0, d.Y1, d.σ1
oracle_b = twosided_tail.(Y1, d.b, σ1^2)
oracle_G = pb_pvalues(G, Y1, Y0, σ1)
sham = sham_pvalues(Y1, Y0, σ1)
normal_hb = normal_hb_pvalues(Y1, Y0, σ1)
npmle = pb_pvalues(npmle_prior(Y0), Y1, Y0, σ1)
dp = bnp_pvalues(Y1, Y0, σ1; model=:dp, seed=20_000 + 10seed + 1)
dpgm = bnp_pvalues(Y1, Y0, σ1; model=:dpgm, seed=20_000 + 10seed + 2)

pvalues = (; oracle_b, oracle_G, sham, normal_hb, npmle, dp, dpgm)
jldsave(file * ".next"; task, seed, γ, is_alt=d.is_alt, pvalues)
mv(file * ".next", file)
