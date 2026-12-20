using JLD2, CSV, DataFrames, Statistics, MultipleTesting

function performance(p, alt)
    bh = adjust(p, BenjaminiHochberg()) .<= 0.1
    (; typeI=mean(p[.!alt] .<= 0.01), power=mean(p[alt] .<= 0.01),
       FDR=count(bh[.!alt]) / max(count(bh), 1), powerBH=mean(bh[alt]))
end

study = only(ARGS)
folder = joinpath("runs", study)
# The NPMLE reached the iteration limit on these two data sets in the paper.
tasks = study == "location" ? setdiff(1:1000, [359, 990]) :
        study == "median" ? (1:100) : (1:400)
rows = NamedTuple[]
for task in tasks
    d = load(joinpath(folder, "$task.jld2"))
    seed, alt = d["seed"], d["is_alt"]
    @assert task == d["task"] && length(alt) == 10_000 && count(alt) == 1000
    if study == "location"
        ξ = 1 + 0.5 * (mod(task-1, 10) ÷ 2)
        setting = isodd(task) ? "homo" : "hetero"
        design = (; setting, xi=ξ)
        bh = d["sens"]
        push!(rows, (; design..., seed, method="sens", typeI=missing, power=missing,
                      FDR=count(bh[.!alt]) / max(count(bh), 1), powerBH=mean(bh[alt])))
    elseif study == "bias"
        design = (; gamma=d["γ"])
    else
        design = (;)
    end
    for (name, p) in pairs(d["pvalues"])
        @assert all(x -> 0 <= x <= 1, p)
        push!(rows, (; design..., seed, method=String(name), performance(p, alt)...))
    end
end

df = DataFrame(rows)
CSV.write(joinpath(folder, "by_seed.csv"), df)
groups = study == "location" ? [:setting, :xi, :method] :
         study == "bias" ? [:gamma, :method] : [:method]
metrics = [:typeI, :power, :FDR, :powerBH]
summary_table = DataFrames.combine(groupby(df, groups), nrow => :reps, metrics .=> mean .=> metrics)
sort!(summary_table, groups)
CSV.write("results/$study.csv", summary_table)
show(summary_table; allrows=true, allcols=true)
println()

# Pointwise 99% posterior intervals and last draw in the first replicate.
if study == "location"
    for (task, ξ) in zip((2, 6, 10), 1:3)
        CSV.write("results/density_$ξ.csv", load("$folder/$task.jld2", "bands"))
    end
elseif study == "median"
    CSV.write("results/density_median.csv", load("$folder/1.jld2", "bands"))
end
