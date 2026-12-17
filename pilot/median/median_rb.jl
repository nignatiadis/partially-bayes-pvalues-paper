# Tail probabilities from the four long chains for the first median replicate.
using Empirikos, EmpirikosBNP, StaticArrays
include("../../simulation_sampling.jl")

folder = ARGS[1]
total, task = parse.(Int, ARGS[2:3])
block = 100_000
chain, start = task % 4, (1 + task ÷ 4) * block
@assert block <= start < total && total % block == 0
path(c, b) = joinpath(folder, "chain_$c", "polya_$b.jld2")

# Use the same units in every chain. Omit the first block as burn-in.
function counts(c, b)
    x, y, n, p = load(path(c, b), "first", "last", "completed", "protocol")
    @assert n == p.retained == block && p.start == b && p.example == "median"
    @assert p.seed == 1 + 100_000c
    x + y
end
counting = [(1 .+ sum(counts(c, b) for b in block:block:total-1)) ./ (1 + total - block) for c in 0:3]
units = findall(mean(counting) .<= 0.1)

# Reproduce the observed medians and check the configurations against the checkpoint.
Random.seed!(1)
function replicate()
    Z = rand(Exponential() - median(Exponential()), 10_000, 12)
    Z[sample(1:10_000, 1_000, replace=false), :] .+= 1.5 / sqrt(12)
    Z
end
replicate()
Z = replicate()
μ, t = mean.(eachrow(Z)), median.(eachrow(Z))
s = load(path(chain, start))
gc = s["gc"]
@assert all(gc.data[i].configuration ≈ Z[i, :] .- μ[i] for i in eachindex(t))
configs = EmpirikosBNP._median_config.(gc.data, μ, t)

# Older blocks saved counts only. Replay from the preceding checkpoint, read-only.
function replay()
    prev = load(path(chain, start - block))
    @assert prev["completed"] == block && prev["version"] == VERSION == s["version"]
    p = (; s["protocol"]..., rb_thin = 100)
    copy!(Random.default_rng(), prev["rng"])
    draws = []
    x, y = zeros(Int, p.n), zeros(Int, p.n)
    for (offset, target) in ((0, x), (block ÷ 2, y))
        for j in 1:p.chunk:block÷2
            n = min(p.chunk, block ÷ 2 - j + 1)
            v, _, d = retained_batch!(prev["gc"], t, p, offset + j, n, nothing, nothing, t .- μ)
            target .+= v
            append!(draws, d)
        end
    end
    @assert x == s["first"] && y == s["last"] && copy(Random.default_rng()) == s["rng"]
    draws
end
draws = isempty(s["draws"]) ? replay() : s["draws"]
@assert length(draws) == block ÷ 100
R = reduce(hcat, [rb_pvals((d,), gc.vp.base_polya, configs, t, units) for d in draws])
out = mkpath("median_rb_$total")
jldsave(joinpath(out, "chain_$(chain)_$start.jld2"); units, R, counting = counting[chain + 1])
