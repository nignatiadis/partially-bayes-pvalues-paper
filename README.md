# Partially Bayes p-values for large-scale inference

Nikolaos Ignatiadis and Li Ma

Run the commands below from the root of the repository. The analyses write CSV files to
`results/`. The figures read these files. The small tables in `reference/` give the
values from the paper for comparison.

## Setup

We used Julia 1.10.14. The main project pins [EmpirikosBNP.jl](https://github.com/nignatiadis/EmpirikosBNP.jl),
which implements the samplers. The plotting packages have their own project in `figures/`.

On the cluster, make R available before installing the Julia packages. We used
`module load R/4.4.1` on Midway. SENS uses the R package `HDInterval`. The NPMLE
fits require a MOSEK license.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. simulations/test.jl
```

## Simulations

Each command submits the replicates and a job to summarize them. The Slurm account and
partition in the two submission scripts are those we used on Midway. Change them for
your cluster. On Midway submit the location study on its own, as the array and its
summary use 999 of the 1,000 job slots.

```sh
bash simulations/submit.sh location
bash simulations/submit.sh bias
bash simulations/submit.sh median
```

| Study | Script | Results | Paper |
|---|---|---|---|
| Symmetric location | [location.jl](simulations/location.jl) | `location.csv`, `density_1.csv` through `density_3.csv` | Figures 4 and 5 |
| Noisy estimate of bias | [bias.jl](simulations/bias.jl) | `bias.csv` | Figure 6 |
| Medians | [location.jl](simulations/location.jl) | `median.csv`, `density_median.csv` | Supplement J.1 and Figure S1 |

To inspect a single replicate, run e.g. `julia --project=. simulations/location.jl location 1`.
The individual p-values and `by_seed.csv` are in `runs/<study>/`. The density plots use
the first replicate. For Figure 5 we use the heteroscedastic setting.

We used 100 replicates per setting. In the location study the NPMLE reached the
iteration limit for tasks 359 and 990. We omit these two data sets for all methods,
leaving 99 replicates for each variance distribution at ξ = 3. Figure 4 uses the
Normal PB curve for the joint EPB and Normal PB legend entry. Both are in `location.csv`.

## Palmieri et al.

```sh
bash data_applications/palmieri/submit.sh
bash data_applications/palmieri/submit.sh --flip
```

Both commands start from [palmieri_pairwise.csv](data_applications/palmieri/palmieri_pairwise.csv),
with 16,125 rows and 12 paired differences. To reconstruct this input from E-MTAB-2967,
see [palmieri_preprocessing.R](data_applications/palmieri/palmieri_preprocessing.R).
Run it from its directory with the Bioconductor workflow `maEndToEnd` and `readr` installed.
It excludes patients 2826, 3262 and 3332 and keeps transcript clusters with a single
distinct gene symbol.

Each command submits four chains. To accommodate the 28-hour wall time, two consecutive
jobs run each chain. The second reads the state of the first, including the random
number generator. The scripts schedule the remaining calculations automatically.

* [run_chains.jl](data_applications/palmieri/run_chains.jl) fits Normal PB and then
  Pólya PB. Each Pólya chain has 100,000 burn-in and 1,000,000 retained sweeps.
* [pvalues.jl](data_applications/palmieri/pvalues.jl) averages conditional tail
  probabilities every 100th sweep for the 400 genes with the smallest counting p-values.
  The other genes keep their counting estimates.
* [boundary.jl](data_applications/palmieri/boundary.jl) estimates both curves in Figure 7a.
  [diagnostics.jl](data_applications/palmieri/diagnostics.jl) gives the intervals in Figure 7b
  and the diagnostic table in Supplement J.3.

At 0.001 the t-test, Normal PB and Pólya PB yield 54, 109 and 129 discoveries,
respectively, and 10, 15 and 20 after sign flipping. The gene-level diagnostics
are in `runs/palmieri/diagnostics_by_gene.csv`.

## Sham experiments

The data and Stan model are in [Slamming-the-sham](data_applications/Slamming-the-sham).
We used R 4.5.1 and rstan 2.32.7. The script uses four cores. It averages over all
two million post-warmup draws and keeps every 500th draw for the boxplots.

```sh
(cd data_applications/Slamming-the-sham && Rscript chickens.R)
```

## Figures

Only the CSV files in `results/` need to be copied back from the cluster. The following
commands use TeX Live (including PGFPlots, pdfLaTeX and LuaLaTeX) and ggplot2.
The PDF filenames agree with those in the manuscript.

```sh
cd figures
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. palmieri.jl
julia --project=. densities.jl
Rscript chickens.R
for f in *.tex; do pdflatex -halt-on-error "$f" || exit 1; done
```
