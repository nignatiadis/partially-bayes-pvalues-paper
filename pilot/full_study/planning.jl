function validate_result(path, p)
    saved = load(path)
    @assert saved["protocol"] == p "Incompatible result: $path"
    @assert keys(saved["results"]) == METHODS
    alternative = saved["alternative"]
    @assert length(alternative) == p.n && count(alternative) == p.n1
    for method in METHODS
        expected = if hasproperty(saved["pvalues"], method)
            pvalue_metrics(alternative, getproperty(saved["pvalues"], method))
        else
            rejection_metrics(alternative, saved["decisions"][method])
        end
        @assert getproperty(saved["results"], method) == expected
    end
    nothing
end

function prepare_study(pilot, output)
    verify_environment()
    # Fail before importing anything if a pilot result is missing or incompatible.
    for seed in 1:50
        validate_result(joinpath(pilot, "method_res_$(10seed).jld2"), protocol(seed))
    end
    for task in (2, 6, 10)
        d, pb = load_seed1(task_protocol(task); path = laptop_cache(task))
        for method in (:neal2, :neal_polya), window in (:full, :first, :last)
            pvalue_metrics(d.alternative, getproperty(pb[method], window))
        end
    end
    mkpath(scenario_dir(output, 10))
    for seed in 1:50
        source = joinpath(pilot, "method_res_$(10seed).jld2")
        destination = result_path(output, 10seed)
        if isfile(destination)
            bytes2hex(open(sha256, source)) == bytes2hex(open(sha256, destination)) ||
                error("Existing imported result differs from the pilot: $destination")
        else
            temporary = destination * ".next"
            cp(source, temporary; force = true)
            mv(temporary, destination)
        end
    end
    remaining = Int[]
    for task in 1:1000
        path = result_path(output, task)
        if isfile(path)
            validate_result(path, task_protocol(task))
        else
            push!(remaining, task)
        end
    end
    open(joinpath(output, "remaining_tasks.txt"), "w") do io
        print(io, join(remaining, ','))
    end
    println("Validated 50 pilot results. Remaining tasks: $(length(remaining)).")
    println("Tasks 2 and 6 reuse laptop PB fits; only their comparator methods need running.")
    remaining
end
