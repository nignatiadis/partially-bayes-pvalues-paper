using QuadGK

# Sign-flip test. For the two-sided test we may fix the first sign at +1.
function signflip(Z)
    n, K = size(Z)
    signs = ones(K)
    observed = abs.(vec(sum(Z, dims=2)))
    counts = ones(Int, n)  # include the observed signs
    for s in Iterators.product(ntuple(_ -> (1.0, -1.0), K-1)...)
        all(==(1), s) && continue
        signs[2:end] .= s
        counts .+= abs.(Z * signs) .>= observed
    end
    counts ./ 2^(K-1)
end

# G-oracle for σ² uniform on [0.5, 2]. Integrate the joint density at u + t
# over σ² by Gauss-Legendre quadrature. Constants cancel in the tail probability.
function kernel(ξ)
    v, w = gauss(24, 0.5, 2.0)
    λ = (std(PGeneralizedGaussian(0, 1, ξ)) ./ sqrt.(v)).^ξ
    w ./= v.^6  # K = 12
    function f(u, t)
        s = sum(x -> abs(x + t)^ξ, u)
        sum(w[j] * exp(-λ[j] * s) for j in eachindex(w))
    end
end

function oracle_pvalue(z, f)
    u = z .- mean(z)
    a = abs(mean(z))
    # Split at the kinks of the integrand and at the two tail cutoffs.
    knots = sort!([-u; -a; a])
    mass(l, r) = first(quadgk(t -> f(u, t), l, r; rtol=1e-6))
    tails = mass(-Inf, first(knots)) + mass(last(knots), Inf)
    center = 0.0
    for j in 2:length(knots)
        l, r = knots[j-1], knots[j]
        if r <= -a || l >= a
            tails += mass(l, r)
        else
            center += mass(l, r)
        end
    end
    tails / (tails + center)
end

# For the centered exponential the conditional density of the sample median
# is proportional to exp(-K t) on [ -log(2) - min(u), ∞ ).
function exponential_oracle(config, t)
    u = config.configuration
    null = Exponential(1 / length(u)) - log(2) - minimum(u)
    cdf(null, -abs(t)) + ccdf(null, abs(t))
end
