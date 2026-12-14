using CSV, JLD2, Random, StatsBase, EmpirikosBNP, Distributions, Statistics, Mmap

# Bounded-memory storage around the package's native sample!/fit! methods.
function trace_row(iteration, components, logalpha, n; tree = nothing)
    occupied = filter(!isempty, components)
    (; iteration, clusters = length(occupied), logalpha,
        mean_variance = sum(c.n * c.param for c in occupied) / n,
        raw_tree_variance = tree === nothing ? NaN : inv(tree.σ^2),
        density_0 = tree === nothing ? NaN : pdf(tree, 0.0),
        density_1 = tree === nothing ? NaN : pdf(tree, 1.0),
        density_2 = tree === nothing ? NaN : pdf(tree, 2.0))
end

# What the Rao-Blackwellized p-values need from a retained draw: the tree and each unit's cluster variance.
function rb_draw(result, j)
    tree = result.realized_pts[j]
    (; branches = reduce(vcat, tree.ρ.θs), location = tree.μ, scale = tree.σ,
        variances = getproperty.(result.components[j], :param),
        assignments = UInt16.(result.assignments[:, j]))
end

# Rao-Blackwellized p-values of the given units: the average over the saved draws of the null tail
# probability given the draw's tree and the unit's cluster variance.
function rb_pvals(draws, prior, data, observed, units)
    sums = zeros(length(units))
    for d in draws
        layers = [d.branches[(2^l - 1):(2^(l + 1) - 2)] for l in 1:prior.J]
        tree = LocationScale(d.location, d.scale, EmpirikosBNP.PolyaTree(prior, layers))
        σs = sqrt.(d.variances[d.assignments[units]])
        sums .+= EmpirikosBNP._pval_custom.(data[units], observed[units], σs, Ref(tree))
    end
    sums ./ length(draws)
end

function retained_batch!(gc, observed, p, first_draw, n, density_path, density_grid, shift)
    result = fit!(gc, false; burnin = 0, samples = n)
    polya = gc isa EmpirikosBNP.NealAlgorithm8Polya
    values = if polya
        vec(sum(abs.(result.Zs_mat .+ shift) .>= abs.(observed); dims = 2))
    else
        n .* EmpirikosBNP._pval_fun(result, observed .* sqrt(p.K))
    end
    trace = [trace_row(first_draw + j - 1, result.components[j], result.log_αs[j], p.n;
        tree = polya ? result.realized_pts[j] : nothing) for j in 1:n]
    if density_path !== nothing
        # Fixed-size columns let a replay overwrite the same draws after interruption.
        open(density_path, isfile(density_path) ? "r+" : "w+") do io
            offset = (first_draw - 1) * length(density_grid) * sizeof(Float64)
            filesize(density_path) >= offset || error("Incomplete density draws")
            seek(io, offset)
            for tree in result.realized_pts
                write(io, Float64.(pdf.(Ref(tree), density_grid)))
            end
        end
    end
    draws = polya && hasproperty(p, :rb_thin) ? [rb_draw(result, j) for j in 1:n if (first_draw + j - 1) % p.rb_thin == 0] : []
    values, trace, draws
end

# Also returns every rb_thin-th retained draw of a Polya chain (see rb_draw), if p has rb_thin.
# The Polya p-values count the retained draws with |Z̄ᵢ⁽ᵇ⁾ + shiftᵢ| >= |observedᵢ|.
# The checkpoint records the committed CSV length. Replay an interrupted batch
# from its saved RNG state after discarding any uncommitted trace rows.
function compact_chain!(gc, observed, p, folder, name; density_path = nothing,
        density_grid = -4:0.01:4, shift = 0, until = p.burnin + p.retained)
    checkpoint = joinpath(folder, name * ".jld2")
    tracepath = joinpath(folder, name * ".csv")
    completed = tracebytes = 0
    polya = gc isa EmpirikosBNP.NealAlgorithm8Polya
    first = zeros(polya ? Int : Float64, p.n)
    last = zero(first)
    draws = []
    if isfile(checkpoint)
        s = load(checkpoint)
        @assert s["protocol"] == p && s["version"] == VERSION
        gc, completed, tracebytes = s["gc"], s["completed"], s["tracebytes"]
        first, last, draws = s["first"], s["last"], s["draws"]
        copy!(Random.default_rng(), s["rng"])
    end
    if density_path !== nothing && completed > p.burnin
        bytes = (completed - p.burnin) * length(density_grid) * sizeof(Float64)
        isfile(density_path) && filesize(density_path) >= bytes || error("Incomplete density draws")
    end
    if tracebytes > 0
        isfile(tracepath) && filesize(tracepath) >= tracebytes || error("Incomplete trace: $tracepath")
    end
    open(tracepath, "a+") do io
        truncate(io, tracebytes)
        seekend(io)
        while completed < until
            warmup = completed < p.burnin
            half = p.burnin + p.retained ÷ 2
            boundary = warmup ? p.burnin : (completed < half ? half : p.burnin + p.retained)
            n = min(p.chunk, boundary - completed, until - completed)
            if warmup
                rows = map(1:n) do j
                    sample!(gc)
                    trace_row(completed + j, gc.components, gc.logα, p.n;
                        tree = polya ? gc.vp.realized_pt : nothing)
                end
            else
                start = completed - p.burnin + 1
                values, rows, new_draws = retained_batch!(gc, observed, p, start, n, density_path, density_grid, shift)
                target = start <= p.retained ÷ 2 ? first : last
                target .+= values
                append!(draws, new_draws)
            end
            phase = warmup ? "warmup" : "retained"
            CSV.write(io, [merge((; phase), row) for row in rows]; writeheader = completed == 0,
                append = completed != 0)
            flush(io)
            completed += n
            jldsave(checkpoint * ".next"; protocol = p, version = VERSION, gc, completed,
                tracebytes = position(io), first, last, draws, rng = copy(Random.default_rng()))
            Base.Filesystem.rename(checkpoint * ".next", checkpoint)
            GC.gc()
        end
    end
    tailprob(x, n) = polya ? (1 .+ x) ./ (1 + n) : x ./ n
    gc, (; full = tailprob(first + last, p.retained), first = tailprob(first, p.retained ÷ 2),
        last = tailprob(last, p.retained ÷ 2)), draws
end

function density_bands(path, retained; grid = -4:0.01:4)
    open(path, "r") do io
        @assert filesize(path) == sizeof(Float64) * length(grid) * retained
        draws = Mmap.mmap(io, Matrix{Float64}, (length(grid), retained))
        limits = [quantile(row, [0.005, 0.995]) for row in eachrow(draws)]
        (; grid, lower = first.(limits), upper = last.(limits), final = draws[:, end])
    end
end
