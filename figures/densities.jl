# Figure 5 and Figure S1
using CSV, Distributions, Plots, LaTeXStrings
import PGFPlotsX
PGFPlotsX.latexengine!(PGFPlotsX.PDFLATEX)
pgfplotsx()

function density_plot(d, noise; title="", ymax=0.8, key=true)
    p = plot(d.grid, pdf.(noise, d.grid), label="Truth", lw=1.3, color=:darkblue,
        alpha=0.9, title=title, grid=true, gridalpha=0.3, gridstyle=:dot,
        framestyle=:box, legend=key ? :topright : false, xlabel=L"z",
        ylabel=key ? L"w(z)" : "", ylim=(0, ymax))
    plot!(p, d.grid, d.lower, fillrange=d.upper, fillalpha=0.55,
        linealpha=0, lw=key ? 1 : 0, color=:gray, label="99% CI")
    plot!(p, d.grid, d.final, lw=1, color=:green, alpha=0.6, label="Post.")
end

panels = map(1:3) do ξ
    d = CSV.File("../results/density_$ξ.csv")
    noise = PGeneralizedGaussian(0, 1, float(ξ))
    density_plot(d, noise / std(noise); title=L"\xi = %$(float(ξ))", key=ξ == 1)
end
p = plot(panels..., layout=(1, 3), size=(850, 250), left_margin=0Plots.mm,
         right_margin=-1Plots.mm, bottom_margin=3Plots.mm, top_margin=2Plots.mm, spacing=0Plots.mm)
savefig(p, "posterior_polya_trees_2.pdf")

PGFPlotsX.latexengine!(PGFPlotsX.LUALATEX)
d = CSV.File("../results/density_median.csv")
savefig(density_plot(d, Exponential() - log(2); ymax=1.2), "polya_density_exponential.pdf")
