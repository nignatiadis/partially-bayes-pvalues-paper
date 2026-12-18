# Data-generating process and p-values for inference with a noisy estimate of bias
# (Section 4.3 of the paper).
#
#   Y1_i ~ N(μ_i + b_i, σ1²),   Y0_i ~ N(b_i, σ0²),   b_i ~ G,
#
# with Y1_i and Y0_i independent given (μ_i, b_i). We test H_i: μ_i = 0 with T_i = Y1_i and
# U_i = Y0_i. We fix σ0 = 1 and index the design by
#
#   γ = |Corr(Y1_i - Y0_i, Y0_i | μ_i, b_i)| = σ0 / sqrt(σ0² + σ1²),
#
# the correlation of Ling et al. (empirical Bayes rebiasing), so that σ1 = σ0 sqrt(1 - γ²) / γ.

using Empirikos, EmpirikosBNP, Distributions, StatsBase, Random, MultipleTesting, MosekTools

const JuMP = Empirikos.JuMP
const σ0 = 1.0

σ1_from_γ(γ) = σ0 * sqrt(1 - γ^2) / γ

function simulate(rng, G, γ; n, π1, μ_alt, signed_effects = false)
    σ1 = σ1_from_γ(γ)
    n1 = round(Int, π1 * n)
    is_alt = falses(n)
    is_alt[1:n1] .= true
    μ = ifelse.(is_alt, μ_alt, 0.0)
    signed_effects && (μ[1:div(n1, 2)] .*= -1)
    b = rand(rng, G, n)
    Y0 = b .+ σ0 .* randn(rng, n)
    Y1 = μ .+ b .+ σ1 .* randn(rng, n)
    (; Y0, Y1, b, μ, is_alt, σ1)
end

# P(|X| ≥ |t|) for X ~ N(m, v): the oracle p-value function of the paper at b = m when v = σ1².
function twosided_tail(t, m, v)
    s = sqrt(v)
    ccdf(Normal(), (abs(t) - m) / s) + cdf(Normal(), (-abs(t) - m) / s)
end

#---------------------------------------------------------------------------------------------
# G a finite mixture of normals Σ_k w_k N(a_k, A_k) (A_k = 0 for atoms): integrate the oracle
# p-value function over b | Y0 under G. Used for the oracle (true G) and the NPMLE.
#---------------------------------------------------------------------------------------------
mixture_parts(G::Normal) = ([mean(G)], [var(G)], [1.0])
mixture_parts(G::MixtureModel{Univariate,Continuous,<:Normal}) =
    (mean.(components(G)), var.(components(G)), probs(G))
mixture_parts(G::DiscreteNonParametric) = (support(G), zeros(length(support(G))), probs(G))

function pb_pvalues(G, Y1, Y0, σ1)
    a, A, w = mixture_parts(G)
    keep = w .> 1e-12
    a, A, w = a[keep], A[keep], w[keep]
    logπ = similar(a)
    map(eachindex(Y1)) do i
        for k in eachindex(a)
            logπ[k] = log(w[k]) + logpdf(Normal(a[k], sqrt(σ0^2 + A[k])), Y0[i])
        end
        π = exp.(logπ .- maximum(logπ))
        p = 0.0
        for k in eachindex(a)
            shrink = A[k] / (A[k] + σ0^2)
            p += π[k] * twosided_tail(Y1[i], shrink * Y0[i] + (1 - shrink) * a[k], σ1^2 + shrink * σ0^2)
        end
        p / sum(π)
    end
end

# Fully bias-corrected z-test based on Y1 - Y0.
sham_pvalues(Y1, Y0, σ1) = 2 .* ccdf.(Normal(), abs.(Y1 .- Y0) ./ sqrt(σ0^2 + σ1^2))

#---------------------------------------------------------------------------------------------
# Empirical Bayes: NPMLE of G based on Y0 (Ling et al.), and a normal G fit by maximum
# marginal likelihood.
#---------------------------------------------------------------------------------------------
function _npmle(Zs, grid)
    opt = JuMP.optimizer_with_attributes(Mosek.Optimizer, "QUIET" => true, "MSK_IPAR_NUM_THREADS" => 1)
    prior = fit(NPMLE(DiscretePriorClass(grid), opt), Zs).prior
    w = max.(probs(prior), 0.0)
    prior = DiscreteNonParametric(support(prior), w ./ sum(w))
    loglik = sum(log(pdf(MixtureModel(Normal.(support(prior), σ0), probs(prior)), response(z))) for z in Zs)
    prior, loglik
end

# The NPMLE is computed on a grid over the range of Y0 with spacing at most 0.01, the same rule for
# every γ (Y0 does not depend on γ). We also fit on a 300-point grid and keep the solution with the
# larger marginal likelihood, which guards against occasional stalled solves.
const npmle_spacing = 0.01

function npmle_prior(Y0)
    lo, hi = extrema(Y0)
    fine = range(lo, hi; length = ceil(Int, (hi - lo) / npmle_spacing) + 1)
    coarse = range(lo, hi; length = 300)
    Zs = NormalSample.(Y0, σ0)
    fits = map((fine, coarse)) do grid
        try
            _npmle(Zs, grid)
        catch err
            err isa String && startswith(err, "Status not optimal:") || rethrow()
            @warn "NPMLE failed on the $(length(grid))-point grid" err
            (nothing, -Inf)
        end
    end
    all(isnothing ∘ first, fits) && error("Both NPMLE fits failed")
    first(fits[argmax(last.(fits))])
end

normal_eb_prior(Y0) = Normal(mean(Y0), sqrt(max(var(Y0; corrected = false) - σ0^2, 1e-8)))

#---------------------------------------------------------------------------------------------
# Parametric hierarchical Bayes, as in the sham case study (Section 7.2): G = N(η, τ²) with the
# improper prior p(η, τ) ∝ 1. Integrating out η,
#   p(τ | Y0) ∝ (σ0² + τ²)^{-(n-1)/2} exp{-S / (2(σ0² + τ²))},   S = Σ_i (Y0_i - Ȳ0)²,
#   b_i | Y0, τ ~ N(w Y0_i + (1-w) Ȳ0, w σ0² + (1-w)² (σ0² + τ²)/n),   w = τ² / (σ0² + τ²),
# and we integrate over τ by quadrature.
#---------------------------------------------------------------------------------------------
function normal_hb_pvalues(Y1, Y0, σ1; ngrid = 2_000)
    n = length(Y0)
    Ȳ = mean(Y0)
    S = sum(abs2, Y0 .- Ȳ)
    τmax = sqrt(max(S / (n - 3) * (1 + 10 * sqrt(2 / n)) - σ0^2, 1e-8))
    τs = range(τmax / ngrid, τmax; length = ngrid)
    logpost = [-(n - 1) / 2 * log(σ0^2 + τ^2) - S / (2 * (σ0^2 + τ^2)) for τ in τs]
    weights = exp.(logpost .- maximum(logpost))
    keep = findall(>=(1e-10), weights)
    p = zeros(n)
    for k in keep
        τ2 = τs[k]^2
        w = τ2 / (σ0^2 + τ2)
        v = σ1^2 + w * σ0^2 + (1 - w)^2 * (σ0^2 + τ2) / n
        p .+= weights[k] .* twosided_tail.(Y1, w .* Y0 .+ (1 - w) * Ȳ, v)
    end
    p ./ sum(weights[keep])
end

#---------------------------------------------------------------------------------------------
# Hierarchical Bayes with a Dirichlet process (DP) or Dirichlet process Gaussian mixture (DPGM)
# prior on G, fit to Y0:
#   DP:    G ~ DP(c, G0)
#   DPGM:  G = Q * N(0, A),  Q ~ DP(c, G0),  A / σ0² ~ Beta(2, 5)
# with c ~ Gamma(2, 2) (shape-scale) and G0 = N(Ȳ0, 9 Var(Y0)), as in Ignatiadis and Kankanala.
# Sampling uses Neal's Algorithm 2 (EmpirikosBNP). Given the partition and A, the cluster mean
# and b_i are integrated out analytically, so each retained sweep contributes the exact
# conditional tail probability for every unit.
#---------------------------------------------------------------------------------------------
function _accumulate_pvalues!(p, sampler, A, Y1, Y0, σ1, G0)
    cluster_posterior = Dict{Int,Tuple{Float64,Float64}}()
    w = A / (A + σ0^2)
    for i in eachindex(Y0)
        k = sampler.assignments[i]
        m_k, v_k = get!(cluster_posterior, k) do
            post = Empirikos.posterior(sampler.components[k].sample, G0)
            (mean(post), var(post))
        end
        p[i] += twosided_tail(Y1[i], w * Y0[i] + (1 - w) * m_k, σ1^2 + w * σ0^2 + (1 - w)^2 * v_k)
    end
    p
end

function bnp_pvalues(Y1, Y0, σ1; model, burnin, samples, seed)
    Random.seed!(seed)
    Zs = NormalSample.(Y0, σ0)
    G0 = Normal(mean(Y0), 3std(Y0))
    sampler = if model == :dp
        EmpirikosBNP.NealAlgorithm2(Zs; prior = G0, α_dist = Gamma(2, 2))
    elseif model == :dpgm
        EmpirikosBNP.NealAlgorithm2GaussianConvolution(Zs; prior = G0, α_dist = Gamma(2, 2),
                                                       A_dist = σ0^2 * Beta(2, 5))
    else
        throw(ArgumentError("model must be :dp or :dpgm"))
    end
    for _ in 1:burnin
        sample!(sampler)
    end
    p = zeros(length(Y0))
    nclusters = Vector{Int}(undef, samples)
    As = Vector{Float64}(undef, samples)
    for b in 1:samples
        sample!(sampler)
        A = model == :dp ? 0.0 : sampler.A
        _accumulate_pvalues!(p, sampler, A, Y1, Y0, σ1, G0)
        nclusters[b] = count(!isempty, sampler.components)
        As[b] = A
    end
    (pvalues = p ./ samples, nclusters, As)
end

#---------------------------------------------------------------------------------------------
# Metrics as in Section 6: fixed threshold 0.01 and Benjamini-Hochberg at level 0.1.
#---------------------------------------------------------------------------------------------
function evaluate(pvals, is_alt; α_pval = 0.01, α_bh = 0.1)
    rejected = adjust(pvals, BenjaminiHochberg()) .<= α_bh
    discoveries = sum(rejected)
    true_discoveries = sum(rejected .& is_alt)
    (Uniformity_Pval = mean(pvals[.!is_alt] .<= α_pval),
     Power_Pval = mean(pvals[is_alt] .<= α_pval),
     FDP_BH = (discoveries - true_discoveries) / max(discoveries, 1),
     Power_BH = true_discoveries / max(sum(is_alt), 1))
end
