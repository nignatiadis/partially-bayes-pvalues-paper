# Partially Bayes p-values for large-scale inference

Reproduction code for the working paper "Partially Bayes p-values for large-scale inference"

## Authors

- Nikolaos Ignatiadis (ignat@uchicago.edu)
- Li Ma (li.ma@uchicago.edu)

## Abstract

We seek to conduct statistical inference for a large collection of primary parameters, each with its own nuisance parameters. Our approach is partially Bayesian, in that we treat the primary parameters as fixed while we model the nuisance parameters as random and drawn from an unknown distribution which we endow with a nonparametric prior. We compute partially Bayes p-values by conditioning on nuisance parameter statistics, that is, statistics ancillary for the primary parameters and informative about the nuisance parameters. The proposed p-values have a Bayesian interpretation as tail areas computed with respect to the posterior distribution of the nuisance parameters. Similarly to the conditional predictive p-values of Bayarri and Berger, the partially Bayes p-values avoid double use of the data (unlike posterior predictive p-values). A key ingredient of our approach is that we model nuisance parameters hierarchically across problems. We show how sharing information across problems can lead to approximate calibration as the number of problems grows, even when the per-problem sample size remains fixed. We illustrate our proposal in several applications. As a leading example, we consider testing for locations in a location-scale model with unknown distribution shape, using a Dirichlet process to model the scales and Pólya trees to model the shape. Partially Bayes p-values build on the Bayesian nonparametric toolkit to improve power in settings wherein purely frequentist alternatives are overly conservative.

**Keywords:** Nuisance parameters, Bayesian nonparametrics, compound p-values, Dirichlet process mixture models, Pólya trees

## Setup

We used Julia 1.10.14. Run the following commands from the root of the repository.
On Midway, we first loaded R with `module load R/4.4.1`. SENS requires the R package
`HDInterval` and fitting the NPMLE requires a MOSEK license.

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()  # installs exact versions from Manifest.toml
```

Key dependencies include `Empirikos`, `EmpirikosBNP`, `Distributions`, `JLD2`, `CSV`, `DataFrames`, `PGFPlotsX`, and `MultipleTesting`.

**The bulk of algorithm implementation has been done in the `EmpirikosBNP` package, available at https://github.com/nignatiadis/EmpirikosBNP.jl/.**

## Reproducing the Simulations

| Study | Script | Results | Paper |
|---|---|---|---|
| Symmetric location | [location.jl](simulations/location.jl) | `location.csv`, `density_1.csv` through `density_3.csv` | Figures 4 and 5 |
| Noisy estimate of bias | [bias.jl](simulations/bias.jl) | `bias.csv` | Figure 6 |
| Medians | [location.jl](simulations/location.jl) | `median.csv`, `density_median.csv` | Supplement J.1 and Figure S1 |

### Running simulations

**One replicate locally**

```bash
julia --project=. simulations/location.jl location 1
```

**Full simulations on a SLURM cluster**

The submission scripts specify the account and partition we used on Midway.
On Midway, submit the location simulation separately since it uses 999 of the
1,000 job slots.

```bash
bash simulations/submit.sh location
bash simulations/submit.sh bias
bash simulations/submit.sh median
```

To test the samplers locally, run `julia --project=. simulations/test.jl`.

### Analyzing results

Each submission runs [summarize.jl](simulations/summarize.jl) once all replicates
have finished. The results for each replicate are in `runs/<study>/by_seed.csv`.
The averages are in `results/` and the corresponding values from the paper are in
`reference/`.

We used 100 replicates per setting (99 for each variance distribution at ξ = 3
since the NPMLE reached the iteration limit for tasks 359 and 990). We omit these
two data sets for all methods.

The curve labeled “EPB & Normal PB” in Figure 4 is that of Normal PB. We report
both in `location.csv`. Figures 5 and S1 use the first replicate of the
heteroscedastic location and median simulations, respectively.

## Data Applications

### Palmieri microarray analysis

```bash
bash data_applications/palmieri/submit.sh         # Figures 2 and 7 and Supplement J.3
bash data_applications/palmieri/submit.sh --flip  # Figure S2
```

Each command submits four chains and the jobs to analyze them. Both analyses use
[palmieri_pairwise.csv](data_applications/palmieri/palmieri_pairwise.csv).
To reproduce this file from E-MTAB-2967, run
[palmieri_preprocessing.R](data_applications/palmieri/palmieri_preprocessing.R)
from its directory with `maEndToEnd` and `readr` installed.

At 0.001 we obtained 54, 109 and 129 discoveries for the t-test, Normal PB and
Pólya PB, respectively (10, 15 and 20 after sign flipping).

### Slamming-the-sham chicken experiment

For Figure 8 and Supplement J.4 we used R 4.5.1 and rstan 2.32.7.

```bash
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
pdflatex -halt-on-error -jobname=histograms_palmieri_flip histograms_palmieri.tex
```
