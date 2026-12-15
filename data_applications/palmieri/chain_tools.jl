using Statistics
using LinearAlgebra

# Effective sample size (Geyer's initial monotone sequence estimator)
function ess(x)
    n = length(x)
    z = x .- mean(x)
    autocor(k) = @views dot(z[1:n-k], z[1+k:n]) / dot(z, z)
    ess_sum = 0.0
    previous = Inf
    for k in 0:(n ÷ 2 - 1)
        pair = min(autocor(2k) + autocor(2k + 1), previous)
        pair <= 0 && break
        ess_sum += pair
        previous = pair
    end
    n / (2 * ess_sum - 1)
end

# Split R-hat: each chain is cut into two halves
function rhat(chains)
    n = minimum(length, chains) ÷ 2
    halves = [chain[(h-1)*n .+ (1:n)] for chain in chains for h in 1:2]
    W = mean(var.(halves))
    B = n * var(mean.(halves))
    sqrt(((n - 1) / n * W + B / n) / W)
end
