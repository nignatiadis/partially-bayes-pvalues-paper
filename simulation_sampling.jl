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

# Sum, over the retained draws whose number is a multiple of thin, of each unit's exact null
# tail probability given the draw's tree and the unit's cluster variance (Rao-Blackwellization).
rb_sums(result, observed, first_draw, thin) = EmpirikosBNP._rb_pval_sums(result, observed,
    filter(j -> (first_draw + j - 1) % thin == 0, axes(result.Zs_mat, 2)))

function retained_batch!(gc, observed, p, first_draw, n, density_path)
    result = fit!(gc, false; burnin = 0, samples = n)
    polya = gc isa EmpirikosBNP.NealAlgorithm8Polya
    values = if polya
        [vec(sum(abs.(result.Zs_mat) .>= abs.(observed); dims = 2)) rb_sums(result, observed, first_draw, p.rb_thin)]
    else
        n .* EmpirikosBNP._pval_fun(result, observed .* sqrt(p.K))
    end
    trace = [trace_row(first_draw + j - 1, result.components[j], result.log_αs[j], p.n;
        tree = polya ? result.realized_pts[j] : nothing) for j in 1:n]
    if density_path !== nothing
        # Fixed-size columns let a replay overwrite the same draws after interruption.
        grid = -4:0.01:4
        open(density_path, isfile(density_path) ? "r+" : "w+") do io
            offset = (first_draw - 1) * length(grid) * sizeof(Float64)
            filesize(density_path) >= offset || error("Incomplete density draws")
            seek(io, offset)
            for tree in result.realized_pts
                write(io, Float64.(pdf.(Ref(tree), grid)))
            end
        end
    end
    values, trace
end

# The checkpoint records the committed CSV length. Replay an interrupted batch
# from its saved RNG state after discarding any uncommitted trace rows.
function compact_chain!(gc, observed, p, folder, name; density_path = nothing, until = p.burnin + p.retained)
    checkpoint = joinpath(folder, name * ".jld2")
    tracepath = joinpath(folder, name * ".csv")
    completed = tracebytes = 0
    polya = gc isa EmpirikosBNP.NealAlgorithm8Polya
    first = polya ? zeros(p.n, 2) : zeros(p.n)  # Polya columns: exceedance counts, RB sums
    last = zero(first)
    if isfile(checkpoint)
        s = load(checkpoint)
        @assert s["protocol"] == p && s["version"] == VERSION
        gc, completed, tracebytes = s["gc"], s["completed"], s["tracebytes"]
        first, last = s["first"], s["last"]
        copy!(Random.default_rng(), s["rng"])
    end
    if density_path !== nothing && completed > p.burnin
        bytes = (completed - p.burnin) * length(-4:0.01:4) * sizeof(Float64)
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
                values, rows = retained_batch!(gc, observed, p, start, n, density_path)
                target = start <= p.retained ÷ 2 ? first : last
                target .+= values
            end
            phase = warmup ? "warmup" : "retained"
            CSV.write(io, [merge((; phase), row) for row in rows]; writeheader = completed == 0,
                append = completed != 0)
            flush(io)
            completed += n
            jldsave(checkpoint * ".next"; protocol = p, version = VERSION, gc, completed,
                tracebytes = position(io), first, last, rng = copy(Random.default_rng()))
            Base.Filesystem.rename(checkpoint * ".next", checkpoint)
            GC.gc()
        end
    end
    tailprob(x, n) = polya ? (1 .+ x[:, 1]) ./ (1 + n) : x ./ n
    windows(f) = (; full = f(first + last, p.retained), first = f(first, p.retained ÷ 2),
        last = f(last, p.retained ÷ 2))
    polya || return gc, windows(tailprob)
    @assert (p.retained ÷ 2) % p.rb_thin == 0
    gc, merge(windows(tailprob), (; rb = windows((x, n) -> x[:, 2] ./ (n ÷ p.rb_thin))))
end

function density_bands(path, retained)
    grid = -4:0.01:4
    open(path, "r") do io
        @assert filesize(path) == sizeof(Float64) * length(grid) * retained
        draws = Mmap.mmap(io, Matrix{Float64}, (length(grid), retained))
        limits = [quantile(row, [0.005, 0.995]) for row in eachrow(draws)]
        (; grid, lower = first.(limits), upper = last.(limits), final = draws[:, end])
    end
end
