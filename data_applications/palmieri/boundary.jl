# Fig. 5a. Regress the conditional tail probabilities on S², then invert at 0.001.
using EmpirikosBNP, Empirikos, Distributions, StaticArrays, JLD2, QuadGK
using Statistics, MultipleTesting, CSV, DataFrames

const DIR = get(ENV, "PALMIERI_DIR", joinpath(@__DIR__, "output", "chains_202612"))
const grid = exp.(range(log(0.025), log(8), length=1601))
part(id) = joinpath(DIR, "boundary_$(SKIP)_$(STOP)_$(STEP)_$id.jld2")

# In units of the tree scale, the density on each leaf is proportional to
# (1 + x²/6)^(-9/2) times the leaf probability (variance-standardized t₈ base).
function tails(config, scale, prior, weights)
    u = config.configuration ./ scale
    leaf(x) = prod(v -> weights[1 + EmpirikosBNP._searchsortedlast(prior.split_lookup, abs(x+v))], u)
    function smooth(x)
        h = prod(v -> 1 + (x+v)^2/6, u)
        inv(h^4 * sqrt(h))
    end
    density(x) = leaf(x) * smooth(x)

    # Split at the tree boundaries and at ±t for every t on the grid.
    t = grid ./ scale
    points = [-t; t]
    for v in u, s in prior.stored_splits[end]
        push!(points, -s-v, s-v)
    end
    sort!(points)
    mass = zeros(length(t) + 1)
    mass[end] = quadgk(density, -Inf, first(points))[1] + quadgk(density, last(points), Inf)[1]
    for j in 2:length(points)
        a, b = points[j-1], points[j]
        a == b && continue
        bin = 1 + searchsortedlast(t, abs((a+b)/2))
        w = leaf((a+b)/2)  # constant on this interval
        n = ceil(Int, (b-a)/0.0025)
        h = (b-a)/(2n)
        for k in 1:n
            m = a + (2k-1)*h
            mass[bin] += w*h * (smooth(m-h/sqrt(3)) + smooth(m+h/sqrt(3)))
        end
    end
    for j in length(t):-1:1
        mass[j] += mass[j+1]
    end
    mass[2:end] ./ mass[1]
end

function run_part(id)
    chain = joinpath(DIR, "chain_$(cld(id, 10))")
    data, prior = load(joinpath(chain, "design.jld2"), "data", "base_polya")
    @assert prior.symmetrized && prior.J == 8 && Empirikos.unfold(prior.base) == TDist(8)/std(TDist(8))
    start = SKIP + BLOCK * mod(id-1, 10)
    file = part(id)
    sums, done = isfile(file) ? load(file, "sums", "done") : (zeros(length(grid), length(data.configs)), start)
    for b in done+1000:1000:start+BLOCK
        draws, trees, A, V = load(joinpath(chain, "polya", "draws_$b.jld2"),
            "draws", "trees", "assignments", "component_variances")
        @assert draws == b-950:50:b
        for j in STEP:STEP:length(draws)
            layers = [trees.branches[2^l-1:2^(l+1)-2, j] for l in 1:prior.J]
            weights = 2^prior.J .* exp.(EmpirikosBNP.PolyaTree(prior, layers).log_leaf_probs)
            Threads.@threads :static for i in eachindex(data.configs)
                scale = trees.scales[j] * sqrt(V[j][A[i,j]])
                sums[:, i] .+= tails(data.configs[i], scale, prior, weights)
            end
        end
        if b % 50_000 == 0 || b == start + BLOCK
            @assert all(isfinite, sums)
            jldsave(file * ".next"; sums, done=b)
            Base.Filesystem.rename(file * ".next", file)
            println("Completed sweep $b")
        end
    end
end

function cutoff(p)
    j = findfirst(<=(0.001), p)
    @assert !isnothing(j) && j > 1
    grid[j-1] + (grid[j] - grid[j-1]) * (p[j-1] - 0.001) / (p[j-1] - p[j])
end

function sample_variances()
    data = load(joinpath(DIR, "chain_1", "design.jld2"), "data")
    var.(eachrow(data.differences))
end

function combine()
    vars = sample_variances()
    # Compare the curves from chains 1–2 and 3–4 before pooling all four.
    p12 = zeros(length(grid), length(vars))
    p34 = zero(p12)
    for id in 1:40
        sums, done = load(part(id), "sums", "done")
        @assert done == SKIP + BLOCK * mod1(id, 10)
        p = id <= 20 ? p12 : p34
        p .+= sums
    end
    B = 2 * (STOP - SKIP) ÷ (50 * STEP)
    p12 ./= B
    p34 ./= B
    t12, t34 = fit_boundary(vars, p12), fit_boundary(vars, p34)
    println("Chains 1–2 vs. 3–4: median, 95th percentile and maximum absolute difference in cutoffs ",
        quantile(abs.(t12 .- t34), [0.5, 0.95, 1.0]))
    save_boundary("boundary.csv", vars, (p12 .+ p34) ./ 2)
end

# Normal PB. At each draw, compute the tail areas once per cluster.
function normal_boundary()
    vars = sample_variances()
    p = zeros(length(grid), length(vars))
    B = 0
    for c in 1:4, b in 1000:1000:100_000
        file = joinpath(DIR, "chain_$c", "normal_dp", "draws_$b.jld2")
        A, V = load(file, "assignments", "component_variances")
        for j in axes(A, 2)
            probs = [2 .* ccdf.(Normal(0, sqrt(v/12)), grid) for v in V[j]]
            for i in eachindex(vars)
                @views p[:, i] .+= probs[A[i, j]]
            end
            B += 1
        end
    end
    @assert B == 8000
    p ./= B
    save_boundary("normal_boundary.csv", vars, p)
end

function fit_boundary(vars, p)
    # Pool genes with identical sample variances before fitting each regression.
    levels = sort(unique(vars))
    group = searchsortedfirst.(Ref(levels), vars)
    weights = zeros(length(levels))
    fit = zeros(length(grid), length(levels))
    for (i, g) in enumerate(group)
        weights[g] += 1
        @views fit[:, g] .+= p[:, i]
    end
    for row in eachrow(fit)
        row .= MultipleTesting.isotonic_regression(row ./ weights, weights)
    end
    cutoff.(eachcol(fit))[group]
end

function save_boundary(file, vars, p)
    boundary = fit_boundary(vars, p)
    CSV.write(joinpath(DIR, file), (; vars, quantile=cutoff.(eachcol(p)), boundary))
end

task = first(ARGS)
if task == "normal"
    normal_boundary()
else
    # An explicit stride through the saved draws lets us start before rb_chains.jl finishes.
    const SKIP, STOP, STEP = if length(ARGS) == 2
        retained = [only(CSV.File(joinpath(DIR, "chain_$c", "polya", "summary.csv"))).retained for c in 1:4]
        @assert allequal(retained)
        (0, first(retained), ARGS[2] == "all" ? 1 : parse(Int, ARGS[2]))
    else
        load(joinpath(DIR, "rb_chains.jld2"), "SKIP", "cutoff", "STEP")
    end
    const BLOCK = (STOP - SKIP) ÷ 10
    @assert 0 <= SKIP < STOP && SKIP % 1000 == 0 && (STOP - SKIP) % 10_000 == 0
    @assert STEP > 0 && 20 % STEP == 0
    task == "combine" ? combine() : run_part(parse(Int, task))
end
