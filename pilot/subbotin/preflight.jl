include("common.jl")
using MosekTools
verify_environment()
d, pb = load_seed1(protocol(1))
@assert size(d.z) == (10_000, 12) && count(d.alternative) == 1000
for method in (:neal2, :neal_polya), window in (:full, :first, :last)
    pvalue_metrics(d.alternative, getproperty(pb[method], window))
end
run(addenv(`Rscript -e 'library(HDInterval); stopifnot(exists("inverseCDF")); cat("R/HDInterval ready\n")'`, "LC_ALL" => "C"))
ss = ScaledChiSquareSample.(range(0.5, 2.0; length = 40), 11)
z = NormalChiSquareSample.(range(-2, 2; length = 40), ss)
solver = Empirikos.JuMP.optimizer_with_attributes(Mosek.Optimizer, "MSK_IPAR_NUM_THREADS" => 1)
model = Empirikos.EmpiricalPartiallyBayesTTest(; α = 0.1, solver)
pvalues = fit(model, z).pvalue
@assert length(pvalues) == 40 && all(isfinite, pvalues)
println("Preflight passed: pinned Julia/package, seed-1 cache, R/HDInterval and MOSEK solve.")
