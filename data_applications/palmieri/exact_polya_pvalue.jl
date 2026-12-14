# TEMPORARY: the exact Polya tree tail probability from audit/rb_pvalues/exact_polya_pvalue.patch
# (src/gibbs_polya.jl hunk, verbatim). Loaded into EmpirikosBNP efb9c46 with
# Base.include(EmpirikosBNP, ...); delete once the patch is in EmpirikosBNP.

# Two-sided null tail probability of the location given the configuration, with
# noise distribution realized_pt * σ.
_pval_custom(config_sample, z, σ, realized_pt; rtol=0.01) =
    _pval_quadgk(config_sample, z, realized_pt * σ; rtol)

_pval_custom(config_sample, z, σ, realized_pt::Distributions.LocationScale{<:Any,<:Any,<:PolyaTree};
    rtol=0.01) = _pval_tree(_base_kernel(realized_pt.ρ.pt), config_sample, z, realized_pt * σ; rtol)

_pval_tree(::Nothing, config_sample, z, d; rtol) = _pval_quadgk(config_sample, z, d; rtol)

function _pval_quadgk(config_sample, z, d; rtol)
    t_density(t) = exp(ULogarithmic, logpdf(d, config_sample, t))
    norm_const = QuadGK.quadgk(t_density, -Inf, Inf; rtol=rtol)[1]
    normalized_density(t) = t_density(t) / norm_const
    p_upper = QuadGK.quadgk(normalized_density, abs(z), Inf; rtol=rtol)[1]
    p_lower = QuadGK.quadgk(normalized_density, -Inf, -abs(z); rtol=rtol)[1]
    min(Float64(p_upper + p_lower), 1.0)
end

# For d = LocationScale(μ, σ, tree) with a Student-t base, the null density of t is
# proportional to prod_j exp(leaf(x_j)) (1 + (x_j - μ₀)^2 / (σ₀^2 ν))^(-(ν + 1) / 2),
# x_j = (u_j + t - μ) / σ. The leaf term is constant between the points where some
# x_j crosses a finest split, so the line is cut there and at ±|z|, and each piece
# is integrated by quadrature of a smooth integrand.
# rtol is unused: the result does not depend on adaptive error control.
function _pval_tree(kernel::StudentTKernel, config_sample, z, d; rtol)
    μ, σ, tree = params(d)
    σ > 0 || return _pval_quadgk(config_sample, z, d; rtol)
    u = config_sample.configuration
    splits, steps, start = _crossings(tree.pt)
    log_leaf = tree.log_leaf_probs
    c = 1 / (kernel.σ₀^2 * kernel.ν)
    h = (kernel.ν + 1) / 2
    v = [(uj - μ) / σ - kernel.μ₀ for uj in u]        # x_j - μ₀ = v_j + t / σ
    head = ones(Int, length(u))                        # next crossing of each x_j
    leaf = fill(start, length(u))
    crossing(j) = head[j] <= length(splits) ? μ - u[j] + σ * splits[head[j]] : Inf
    next_t = [crossing(j) for j in eachindex(u)]
    # Leaves can have probability 0: count the x_j in them, and sum the log probabilities
    # of the others, so that no -Inf enters the running sum.
    finite(l) = isfinite(l) ? l : 0.0
    log_leaf_sum = length(u) * finite(log_leaf[start])
    in_empty = isfinite(log_leaf[start]) ? 0 : length(u)
    a = abs(z)
    width = 0.0025 * σ * kernel.σ₀                     # longest piece given to one rule
    acc = _TailSum()
    lo, passed = -Inf, 0                               # passed: how many of -a, a are behind lo
    @inbounds while true
        j = _argmin(next_t)
        cut = passed == 0 ? -a : passed == 1 ? a : Inf
        hi = min(next_t[j], cut)
        hi > lo && in_empty == 0 &&
            (acc = _add_piece(acc, lo, hi, log_leaf_sum, v, 1 / σ, c, h, a, width))
        isinf(hi) && break
        if cut <= next_t[j]
            passed += 1
        else
            new = leaf[j] + steps[head[j]]
            log_leaf_sum += finite(log_leaf[new]) - finite(log_leaf[leaf[j]])
            in_empty += isfinite(log_leaf[leaf[j]]) - isfinite(log_leaf[new])
            leaf[j] = new
            head[j] += 1
            next_t[j] = crossing(j)
        end
        lo = hi
    end
    min(acc.tail / acc.total, 1.0)
end

function _argmin(x)
    j = 1
    @inbounds for k in 2:length(x)
        j = ifelse(x[k] < x[j], k, j)
    end
    j
end

# Splits crossed as x increases, the leaf index change at each, and the leaf index
# for x -> -Inf. A symmetrized tree's leaf depends on |x|.
function _crossings(pt::PolyaTreeDistribution)
    s = pt.J == 0 ? Float64[] : pt.stored_splits[pt.J]
    S = length(s)
    pt.symmetrized ? (vcat(-reverse(s), s), vcat(fill(-1, S), fill(1, S)), S + 1) :
        (s, fill(1, S), 1)
end

# Sums of the integrand over all of R and over |t| >= a, both scaled by exp(-m).
struct _TailSum
    m::Float64
    total::Float64
    tail::Float64
end
_TailSum() = _TailSum(-Inf, 0.0, 0.0)

function _add_point(acc::_TailSum, log_f, weight, in_tail)
    m, total, tail = acc.m, acc.total, acc.tail
    if log_f > m
        r = exp(m - log_f)
        m, total, tail = log_f, total * r, tail * r
    end
    f = weight * exp(log_f - m)
    _TailSum(m, total + f, in_tail ? tail + f : tail)
end

function _log_kernel(v, s, c, h)
    p = 1.0
    @inbounds for vj in v
        x = vj + s
        p *= muladd(x * x, c, 1.0)
    end
    -h * log(p)
end

# The breakpoints include ±a, so a piece lies entirely inside or outside the tails.
# Bounded pieces, split evenly to at most width, get a 2-point Gauss-Legendre rule.
# Beyond the outermost crossing the integrand is smooth: adaptive Gauss-Kronrod,
# scaled by its value at the edge.
function _add_piece(acc, lo, hi, log_leaf_sum, v, iσ, c, h, a, width)
    log_f(t) = log_leaf_sum + _log_kernel(v, t * iσ, c, h)
    if isinf(lo) || isinf(hi)
        edge = isinf(lo) ? hi : lo
        m = log_f(edge)
        mass = QuadGK.quadgk(t -> exp(log_f(t) - m), lo, hi; rtol = 1e-12)[1]
        return _add_point(acc, m + log(mass), 1.0, true)
    end
    in_tail = abs(lo + hi) / 2 >= a
    n = ceil(Int, (hi - lo) / width)
    half = (hi - lo) / 2n
    for k in 1:n
        mid = lo + (2k - 1) * half
        for x in (-1 / sqrt(3), 1 / sqrt(3))          # 2-point Gauss-Legendre, weights 1
            acc = _add_point(acc, log_f(mid + half * x), half, in_tail)
        end
    end
    acc
end

