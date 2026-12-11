# Shared by chain_diagnostics.jl and rb_chains.jl.
using Statistics, Distributions, Printf

# Geyer initial monotone sequence ESS; autocorrelations are computed only up to the stopping lag.
function ess(x)
    n, z = length(x), x .- mean(x)
    v = sum(abs2, z) / n
    function ρ(k)
        c = 0.0
        @inbounds @simd for i in 1:(n - k)
            c += z[i] * z[i + k]
        end
        c / (n * v)
    end
    s, previous, k = 0.0, Inf, 0
    while 2k + 1 < n
        Γ = min(ρ(2k) + ρ(2k + 1), previous)
        Γ <= 0 && break
        s, previous, k = s + Γ, Γ, k + 1
    end
    n / (2s - 1)
end

split_halves(chains) = (n = minimum(length, chains) ÷ 2; [c[(h - 1) * n .+ (1:n)] for c in chains for h in 1:2])

function rhat(halves)
    n = length(first(halves))
    W, B = mean(var, halves), n * var(mean.(halves))
    sqrt(((n - 1) / n * W + B / n) / W)
end

# Split R-hat of the raw values, the diagnostic for a posterior mean such as a p-value.
split_rhat_mean(chains) = rhat(split_halves(chains))

# Rank-normalized split R-hat (Vehtari et al., 2021), on the bulk and on the folded tails.
function split_rhat(chains)
    halves = split_halves(chains)
    n = length(first(halves))
    normal_ranks(hs) = (all = reduce(vcat, hs); r = invperm(sortperm(all));
        z = quantile.(Normal(), (r .- 3 / 8) ./ (length(all) + 1 / 4));
        collect(Iterators.partition(z, n)))
    folded = [abs.(h .- median(reduce(vcat, halves))) for h in halves]
    max(rhat(normal_ranks(halves)), rhat(normal_ranks(folded)))
end

# Agreement of the genes with p <= 0.001 (the threshold used in the paper) across chains.
function threshold_summary(P, pooled; threshold = 0.001)
    sets = [Set(findall(<=(threshold), p)) for p in eachcol(P)]
    pooled_set = Set(findall(<=(threshold), pooled))
    found = [count(s -> g in s, sets) for g in pooled_set]
    println("p <= $threshold: per chain $(length.(sets)), pooled $(length(pooled_set)), ",
        "in every chain $(length(intersect(sets...))), in some chain $(length(union(sets...)))")
    println("pooled genes found by 0..$(length(sets)) chains: ", [count(==(k), found) for k in 0:length(sets)])
    println("genes with pooled p in [0.0008, 0.00125]: ", count(p -> 0.0008 <= p <= 0.00125, pooled))
end
