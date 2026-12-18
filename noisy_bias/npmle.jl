# Refit the NPMLE p-values of a finished task with the current grid rule (methods.jl), reusing the
# stored data instead of rerunning the MCMC:
#
#   julia --project=. noisy_bias/npmle.jl TASK_ID
#
# Tasks without a results file, or already fit with the current grid, are skipped.

task_id = parse(Int, ARGS[1])

using JLD2
include(joinpath(@__DIR__, "methods.jl"))

output = get(ENV, "NOISY_BIAS_OUTPUT", joinpath(@__DIR__, "results"))
store = joinpath(output, "bias_$(task_id).jld2")
isfile(store) || exit(0)

r = load(store)
get(r, "npmle_spacing", nothing) == npmle_spacing && exit(0)

d = r["data"]
r["timings"][:npmle] = @elapsed p = pb_pvalues(npmle_prior(d.Y0), d.Y1, d.Y0, r["σ1"])
r["pvalues"][:npmle] = p
r["results"][:npmle] = evaluate(p, r["is_alt"])
r["npmle_spacing"] = npmle_spacing

jldsave(store * ".next"; (Symbol(k) => v for (k, v) in r)...)
mv(store * ".next", store; force = true)
