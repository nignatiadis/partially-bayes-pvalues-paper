# julia --project=. data_applications/palmieri/plot_figures.jl path/to/palmieri_figures.jld2
using JLD2, Distributions, MultipleTesting, Plots, LaTeXStrings

file = only(ARGS)
folder = dirname(abspath(file))
mu_hats, vars, ttest_pvals = load(file, "mu_hats", "vars", "ttest_pvals")
normal_pb, polya_pb = load(file, "normal_pb", "polya_pb")
qs_neal, qs, density = load(file, "normal_q", "polya_q", "density")

pgfplotsx()
theme(:default; background_color_legend=:transparent, foreground_color_legend=:transparent,
    gridalpha=0.3, gridstyle=:dot, framestyle=:box, legendfonthalign=:left,
    thickness_scaling=1.3, size=(420, 330))

function plot_pvalues_qq(p1, p2, p3, names)
    n = length(p1)
    theoretical_q = ((1:n) .- 0.5) ./ n
    breaks = 10.0 .^ (0:-1:-5)
    colors = ("#E69F00", "#56B4E9", "#009E73")
    n_idx = findfirst(theoretical_q .> 0.2)
    idx = vcat(1:n_idx, (n_idx + 1):5:n)
    p = plot(theoretical_q[idx], sort(p1)[idx], label = names[1],
        xlabel = L"Uniform quantile $(P_i)$", ylabel = L"Empirical quantile $(P_i)$",
        xscale = :log10, yscale = :log10, xticks = breaks, yticks = breaks,
        color = colors[1], linewidth = 1.7, legend = :topleft, size = (500, 450))
    plot!(p, theoretical_q[idx], sort(p2)[idx], label = names[2], color = colors[2], linewidth = 1.7)
    plot!(p, theoretical_q[idx], sort(p3)[idx], label = names[3], color = colors[3], linewidth = 1.7)
    plot!(p, [minimum(theoretical_q), 1], [minimum(theoretical_q), 1],
        color = :gray, linestyle = :dash, label = "Uniform", linewidth = 1.3)
    annotate!(p, 0.0095, 0.0005 / 4, text(L"\# P_i \leq 0.001", :left, 10))
    annotate!(p, 0.01, 0.0002 / 4, text("$(names[1]): $(sum(p1 .<= 0.001))", :left, 10))
    annotate!(p, 0.01, 0.0001 / 4, text("$(names[2]): $(sum(p2 .<= 0.001))", :left, 10))
    annotate!(p, 0.01, 0.000045 / 4, text("$(names[3]): $(sum(p3 .<= 0.001))", :left, 10))
    hline!(p, [0.001], linestyle = :dot, label = L"\alpha=0.001", color = :black)
    p
end

function plot_density(d)
    p = plot(xlabel = L"z\phantom{S_i^2}", ylabel = L"w(z)", legend = :topright,
        ylim = (0, 0.63), grid = true, gridalpha = 0.3, gridstyle = :dot,
        framestyle = :box, size = (350, 450))
    plot!(p, d.x, d.lower, fillrange = d.upper, fillalpha = 0.55,
        linealpha = 0, color = :gray, label = "99% CI")
    plot!(p, d.x, d.final_draw, lw = 1, color = :green, alpha = 0.6, label = "Post.")
    plot!(p, d.x, d.normal, lw = 1.3, color = :darkblue, alpha = 0.9,
        linestyle = :solid, label = L"\mathrm{N}(0,1)")
    p
end

# Fig. 2a
p = plot_pvalues_qq(ttest_pvals, normal_pb, polya_pb, ("t-test", "Normal PB", "Pólya PB"))
savefig(p, joinpath(folder, "qqplot_palmieri.pdf"))

# Fig. 5a. Both sets of quantiles are already on the scale of the sample mean.
vars_flat = log.(vars)
sorted_indices = sortperm(vars_flat)
grid = vars_flat[sorted_indices]
isoreg = MultipleTesting.isotonic_regression(qs[sorted_indices])
isoreg_neal = MultipleTesting.isotonic_regression(qs_neal[sorted_indices])
oracle_t = sqrt.(exp.(grid)) .* quantile(TDist(11), 0.9995) ./ sqrt(12)
p = histogram2d(vars_flat, mu_hats, bins=50,
    c=cgrad(:algae, rev=false, scale=:exp), xlabel=L"S_i^2", ylabel=L"\bar{Z}_i",
    xticks=(log.([0.01, 0.1, 1.0, 10.0]), ["0.01", "0.1", "1.0", "10.0"]),
    ylim=(-3.5, 3.5), size=(500, 450))
for (cutoff, color, style, label) in [
    (oracle_t, "#E69F00", :dash, "t-test"),
    (isoreg_neal, "#56B4E9", :solid, "Normal PB"),
    (isoreg, "#009E73", :solid, "Pólya PB")
]
    plot!(p, grid, cutoff, color=color, linestyle=style, label=label, linewidth=1.7)
    plot!(p, grid, -cutoff, color=color, linestyle=style, label="", linewidth=1.7)
end
savefig(p, joinpath(folder, "twod_histogram_palmieri.pdf"))

# Fig. 5b
savefig(plot_density(density), joinpath(folder, "marginal_density_palmieri.pdf"))
