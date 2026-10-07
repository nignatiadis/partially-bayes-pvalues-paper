include("common.jl")
verify_environment()
p = protocol(1)
source = joinpath(ROOT, "audit/single_replicate_100k/task_10")
design = load(joinpath(source, "design.jld2"))
@assert design["task"] == 10 && design["shape"] == 3.0
@assert design["alpha_shape_scale"] == p.alpha_shape_scale
@assert design["burnin"] == p.burnin && design["retained"] == p.retained
@assert design["revision"] == "efb9c46"
@assert design["dp_seed"] == p.dp_seed && design["polya_seed"] == p.polya_seed
prior, expected = design["tree_prior"], original_tree_prior()
@assert prior.J == expected.J && prior.α == expected.α && prior.ρ == expected.ρ
@assert prior.symmetrized == expected.symmetrized && prior.median_centered == expected.median_centered
@assert pdf.(Ref(prior.base), [0.1, 1.0, 3.0]) == pdf.(Ref(expected.base), [0.1, 1.0, 3.0])
d = design["dataset"]
@assert size(d.z) == (p.n, p.K) && count(d.alternative) == p.n1
pb = Dict{Symbol,Any}()
for (sampler, subfolder) in ((:neal2, "normal_dp"), (:neal_polya, "polya"))
    folder = joinpath(source, subfolder)
    @assert isfile(joinpath(folder, "final.jld2"))
    @assert load(joinpath(folder, "checkpoint.jld2"), "phase", "completed") == ("retained", p.retained)
    pb[sampler] = pb_windows(folder, p, sampler; laptop = true)
end
generated = generate_data(p)
@assert generated.z == d.z "Current generator differs from the cached seed-1 observations"
@assert generated.alternative == d.alternative && generated.sigmas == d.sigmas
atomic_save(CACHE; protocol = p, z = d.z, mus = d.mus, sigmas = d.sigmas,
    alternative = d.alternative, data_digest = data_digest(d.z), pb,
    provenance = "Verified laptop task 10: 100k warmup + 100k retained per PB sampler")
println("Exported validated seed-1 PB cache: $CACHE ($(filesize(CACHE)) bytes)")
