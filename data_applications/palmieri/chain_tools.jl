using Statistics

# Split R-hat and effective sample size (Gelman et al., 2013, Sections 11.4–11.5).
# Each column of draws is one chain after burn-in.
function chain_diagnostics(draws)
    n, m = size(draws, 1) ÷ 2, 2 * size(draws, 2)
    x = reshape(draws, n, m)
    W = mean(var(x, dims=1))
    B = n * var(mean(x, dims=1))
    var_plus = ((n - 1) * W + B) / n

    function rho(t)
        s = 0.0
        for j in 1:m
            @simd for i in 1:n-t
                s += abs2(x[i+t, j] - x[i, j])
            end
        end
        V = s / (m * (n - t))
        1 - V / (2 * var_plus)
    end

    # Stop before the first negative pair sum, as in (11.8).
    tau = 1 + 2 * rho(1)
    for t in 2:2:n-2
        pair = rho(t) + rho(t + 1)
        pair < 0 && break
        tau += 2 * pair
    end
    (; rhat=sqrt(var_plus / W), ess=m * n / tau)
end
