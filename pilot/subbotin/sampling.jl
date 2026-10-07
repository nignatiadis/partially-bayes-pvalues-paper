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

function saved_batch!(gc, d, p, folder, first_draw, n)
    result = fit!(gc, false; burnin = 0, samples = n)
    polya = gc isa E.NealAlgorithm8Polya
    values = if polya
        vec(sum(abs.(result.Zs_mat) .>= abs.(d.observed); dims = 2))
    else
        n .* E._pval_fun(result, d.observed .* sqrt(p.K))
    end
    last_draw = first_draw + n - 1
    trace = [trace_row(first_draw + j - 1, result.components[j], result.log_αs[j], p.n;
        tree = polya ? result.realized_pts[j] : nothing) for j in 1:n]
    atomic_save(joinpath(folder, "contribution_$last_draw.jld2"); values, first_draw, last_draw)
    CSV.write(joinpath(folder, "retained_$last_draw.csv"), trace)
    values
end

function sample_chain!(gc, d, p, folder; stop_after = p.retained)
    mkpath(folder)
    polya = gc isa E.NealAlgorithm8Polya
    phase, completed, previous_seconds = "burnin", 0, 0.0
    total = polya ? zeros(Int, p.n) : zeros(p.n)
    checkpoint = joinpath(folder, "checkpoint.jld2")
    if isfile(checkpoint)
        saved = load(checkpoint)
        @assert saved["protocol"] == p
        gc, phase, completed = saved["gc"], saved["phase"], saved["completed"]
        total, previous_seconds = saved["total"], saved["seconds"]
        copy!(Random.default_rng(), saved["rng"])
        saved = nothing
    else
        atomic_save(joinpath(folder, "initial.jld2"); gc, rng = copy(Random.default_rng()))
    end
    started = time()
    elapsed() = previous_seconds + time() - started
    function save_state()
        atomic_save(checkpoint; protocol = p, gc, phase, completed, total,
            seconds = elapsed(), rng = copy(Random.default_rng()))
        GC.gc()
        println((; sampler = basename(folder), phase, completed,
            seconds = round(elapsed(); digits = 1), clusters = count(!isempty, gc.components)))
        flush(stdout)
    end
    if phase == "burnin"
        while completed < p.burnin
            n = min(p.chunk, p.burnin - completed)
            trace = map(1:n) do j
                sample!(gc)
                trace_row(completed + j, gc.components, gc.logα, p.n;
                    tree = polya ? gc.vp.realized_pt : nothing)
            end
            completed += n
            CSV.write(joinpath(folder, "burnin_$completed.csv"), trace)
            save_state()
        end
        atomic_save(joinpath(folder, "burnin_final.jld2"); gc, rng = copy(Random.default_rng()))
        phase, completed = "retained", 0
        save_state()
    end
    while completed < min(stop_after, p.retained)
        n = min(p.chunk, stop_after - completed, p.retained - completed)
        total .+= saved_batch!(gc, d, p, folder, completed + 1, n)
        completed += n
        save_state()
    end
    if completed == p.retained
        pvalues = polya ? (1 .+ total) ./ (completed + 1) : total ./ completed
        atomic_save(joinpath(folder, "final.jld2"); gc, pvalues, completed,
            seconds = elapsed(), rng = copy(Random.default_rng()))
    end
    gc
end
