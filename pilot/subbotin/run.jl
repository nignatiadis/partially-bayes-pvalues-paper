include("common.jl")
include("sampling.jl")
using MosekTools

function comparators(d, p, folder)
    path = joinpath(folder, "comparators.jld2")
    if isfile(path)
        @assert load(path, "protocol", "data_digest") == (p, data_digest(d.z))
        return load(path, "pvalues", "sens_decisions")
    end
    println("Running t-test, EPB, oracle and both SENS variants"); flush(stdout)
    ttest = pvalue.(OneSampleTTest.(eachrow(d.z)))
    solver = Empirikos.JuMP.optimizer_with_attributes(Mosek.Optimizer, "MSK_IPAR_NUM_THREADS" => 1)
    epb_model = Empirikos.EmpiricalPartiallyBayesTTest(; α = p.bh_level, solver)
    epb = fit(epb_model, NormalChiSquareSample.(d.observed .* sqrt(p.K), d.ss)).pvalue
    truth = PGeneralizedGaussian(0, 1, p.shape) / std(PGeneralizedGaussian(0, 1, p.shape))
    oracle = E._pval_custom.(d.configs, d.observed, d.sigmas, Ref(truth); rtol = p.oracle_rtol)
    input, output = joinpath(folder, "sens_input.csv"), joinpath(folder, "sens_decisions.csv")
    CSV.write(input, DataFrame(d.z, :auto); writeheader = false)
    source = joinpath(ROOT, "SENS/SENS_standalone.R")
    wrapper = joinpath(@__DIR__, "sens.R")
    run(addenv(`Rscript $wrapper $source $input $output $(p.bh_level) $(p.sens_general_seed) $(p.sens_gaussian_seed)`, "LC_ALL" => "C"))
    sens = CSV.File(output)
    @assert collect(sens.row) == collect(1:p.n)
    sens_decisions = (; sens_general = Bool.(sens.general), sens_gaussian = Bool.(sens.gaussian))
    pvalues = (; ttest, epb, oracle)
    for v in values(pvalues)
        pvalue_metrics(d.alternative, v)
    end
    atomic_save(path; protocol = p, data_digest = data_digest(d.z), pvalues, sens_decisions,
        sens_source_sha256 = bytes2hex(open(sha256, source)))
    pvalues, sens_decisions
end

function run_pilot(p, output_dir; reuse_seed1 = true, cache = p.task_id == 10 ? CACHE : nothing)
    verify_environment()
    mkpath(output_dir)
    result_path = joinpath(output_dir, "method_res_$(p.task_id).jld2")
    mkpidlock(joinpath(output_dir, "seed_$(p.seed).pid"); wait = false) do
        if isfile(result_path)
            @assert load(result_path, "protocol") == p
            @assert keys(load(result_path, "results")) == METHODS
            println("SKIP complete seed $(p.seed), original task $(p.task_id)")
            return
        end
        cached = reuse_seed1 && p.seed == 1 && cache !== nothing
        d, pb = cached ? load_seed1(p; path = cache) : (generate_data(p), Dict{Symbol,Any}())
        folder = joinpath(output_dir, "chains", "seed_$(p.seed)")
        mkpath(folder)
        design_path = joinpath(folder, "design.jld2")
        if isfile(design_path)
            @assert load(design_path, "protocol", "data_digest") == (p, data_digest(d.z))
        else
            atomic_save(design_path; protocol = p, data_digest = data_digest(d.z), dataset = d,
                tree_prior = original_tree_prior(), julia_version = string(VERSION))
        end
        pvalues, sens_decisions = comparators(d, p, folder)
        if !cached
            Random.seed!(p.dp_seed)
            dp = E.NealAlgorithm2(d.ss; α_dist = Gamma(p.alpha_shape_scale...))
            dp = sample_chain!(dp, d, p, joinpath(folder, "normal_dp"))
            Random.seed!(p.polya_seed)
            polya = E.NealAlgorithm8Polya(deepcopy(d.configs);
                base_polya = original_tree_prior(), neal_cp = deepcopy(dp))
            @assert polya.assignments == dp.assignments && polya.logα == dp.logα
            sample_chain!(polya, d, p, joinpath(folder, "polya"))
            pb[:neal2] = pb_windows(joinpath(folder, "normal_dp"), p, :neal2)
            pb[:neal_polya] = pb_windows(joinpath(folder, "polya"), p, :neal_polya)
        else
            println("Reusing both completed laptop PB fits; no sampling for seed 1")
        end
        pvalues = merge(pvalues, (; neal2 = pb[:neal2].full, neal_polya = pb[:neal_polya].full))
        decisions = Dict{Symbol,BitVector}()
        results = NamedTuple{METHODS}(map(METHODS) do method
            if hasproperty(sens_decisions, method)
                decisions[method] = BitVector(getproperty(sens_decisions, method))
                rejection_metrics(d.alternative, decisions[method])
            else
                v = getproperty(pvalues, method)
                decisions[method] = BitVector(adjust(v, BenjaminiHochberg()) .<= p.bh_level)
                pvalue_metrics(d.alternative, v)
            end
        end)
        atomic_save(result_path; protocol = p, results, pvalues, decisions, pb_windows = pb,
            alternative = d.alternative, data_digest = data_digest(d.z),
            reused_laptop_pb = cached, seed = p.seed, task_id = p.task_id,
            subbotin_param = p.shape, variance_dbn = variance_distribution(p),
            effect_size = p.effect_size, n = p.n, n1 = p.n1, K = p.K,
            julia_version = string(VERSION))
        println("COMPLETE seed $(p.seed): $result_path"); flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (1, 2) || error("Usage: run.jl SEED [OUTPUT_DIR]")
    output = length(ARGS) == 2 ? abspath(ARGS[2]) : joinpath(@__DIR__, "results")
    run_pilot(protocol(parse(Int, ARGS[1])), output)
end
