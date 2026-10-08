# Subbotin calibration pilot

Self-contained cluster runner; `simulation.jl`, the SENS source and package sampler
code are unchanged. This pilot calls the existing package samplers. Its extra code
handles bounded-memory storage, restart and calibration summaries.

## Run on the cluster

On the laptop, `bash pilot/subbotin/bundle.sh` creates
`pilot/subbotin/subbotin_pilot_bundle.tar.gz`. Transfer that archive to the cluster
and extract it into a new directory. From that directory:

```sh
tar -xzf /path/to/subbotin_pilot_bundle.tar.gz
bash pilot/subbotin/setup.sh
bash pilot/subbotin/submit.sh
```

Requirements: Julia **1.10.12**, R and a working MOSEK license, including on compute
nodes. Set `JULIA_BIN` to the Julia executable if needed. The scripts load
`R/4.4.1` when the module command is available; override with `PILOT_R_MODULE`.
Setup installs the missing R package `HDInterval`, instantiates the bundled Julia
manifest, and checks the package revision, laptop cache, R and a small MOSEK solve.
Do not run `Pkg.update()`: the manifest pins the version used on the laptop.

Submission defaults match the existing cluster script: account `pi-ignat`,
partition `caslake`. It creates 50 array tasks without an array concurrency throttle;
the cluster scheduler controls concurrency. Each task requests one CPU, 8 GB and
12 hours, plus a separate dependent summary job.
Account/partition overrides and an output directory setting are supported:

```sh
PILOT_OUTPUT=/your/scratch/subbotin \
    bash pilot/subbotin/submit.sh --account=YOUR_ACCOUNT --partition=YOUR_PARTITION
```

Use a shared filesystem for the extracted directory and output. By default results
go to `pilot/subbotin/results/`, logs to `pilot/subbotin/logs/`. Julia, BLAS and
MOSEK are restricted to one thread per task. Cluster jobs are not submitted by setup.

## Fixed protocol

- 50 datasets: original seeds 1:50, original task IDs 10, 20, ..., 500.
- Heteroscedastic Subbotin shape 3; 10,000 units, 12 observations/unit,
  1,000 alternatives; variance Uniform(0.5, 2); original effect size 2.5.
- The original data-generation RNG sequence is preserved, including its discarded
  initial block. Seed 1 is checked against the actual saved laptop observations.
- Concentration prior: Julia `Gamma(2, 2)` (shape-scale), equivalently shape 2,
  rate 0.5. Both samplers use 100,000 warmup and 100,000 retained sweeps.
- Original symmetric tree prior: depth 8, folded standardized t(8) base,
  interior strength `20*j^2`, rightmost strength 0.1. Polya starts from final DP.
- EmpirikosBNP revision `efb9c4644b39f7d5587570069ed1decf54cbb38c`.
- All seven methods: t-test, Normal-DP, Polya PB, oracle, EPB, SENS General,
  SENS Gaussian. BH at 0.1 for p-value methods; SENS uses its own procedure at 0.1.
  Oracle quadrature tolerance is 0.01, as in the original script.
- DP RNG seed `72000 + task_id`; Polya `73000 + task_id`. The SENS wrapper adds
  explicit R seeds `81000 + task_id` and `82000 + task_id`, without editing SENS.

Seed 1 reuses **only the two completed laptop PB fits**, from the bundled 1.6 MB
cache; its other five methods run on the cluster. The cache contains observations,
truth, full and half-chain p-values, not large chain objects. `export_cache.jl`
is a laptop-only utility; it is not needed on the cluster.

## Storage and restart

Every 1,000 sweeps, save a rolling sampler/RNG checkpoint and diagnostic traces,
then collect garbage. Retained batches also save each unit's p-value contribution.
All 100,000 draws contribute; there is no thinning. Full per-draw trees and latent
data are discarded after each batch, so this pilot does not generate new shape
credible bands. The existing seed-1 tree draws remain in the laptop analysis.

Re-running `submit.sh` skips complete result files and resumes partial chains.
The comparators are also cached after successful completion. An interrupted batch
is replayed from the previous checkpoint. Each seed has a lock against duplicate
writers; after an ungraceful job kill, a stale `seed_N.pid` may need removing, but
only after confirming the previous job is no longer running.

The summary job runs only after all array tasks succeed and refuses to average
an incomplete set. After a failed submission is repaired and resubmitted, cancel
any obsolete dependency-blocked summary job rather than leaving it pending.

## Outputs and interpretation

- `method_res_TASK.jld2`: all seven results, decisions, five methods' p-values,
  null/alternative labels, settings and full/half PB p-values.
- `per_replication.csv`: FDP, power, rejection counts and false discovery counts;
  null-p-value rates at 0.001, 0.002, 0.003, 0.005 and 0.01.
- `summary.csv`: means, Monte Carlo standard errors and approximate 95% t intervals
  across datasets. **FDR is mean FDP**, not pooled false discoveries / rejections.
- PB summaries also compare the first and last 50,000 retained draws. SENS outputs
  decisions, not p-values, so it has no null-p-value-rate rows.

This is a calibration pilot, not a proof of MCMC convergence. Fifty replications
may still leave appreciable Monte Carlo uncertainty. Record its results whether
favorable or unfavorable; they should not be selectively omitted from a later study.
The result metadata retains original task IDs for reuse. The original full-study
submission script is unchanged; use `../full_study/submit.sh` for the longer-chain
rerun with validation and reuse of the completed pilot and laptop fits. See
`../full_study/README.md` for the complete grid and submission instructions.

## Review and local tests

Start with `run.jl` for the sequence of methods, `common.jl` for the fixed protocol,
and `sampling.jl` for checkpointing. `aggregate.jl` defines the reported statistics.

```sh
julia --project=. --startup-file=no --threads=1 pilot/subbotin/test.jl
```

Tests cover the original seed-1 dataset/cache, native versus batched/restarted
sampler results and RNG stream, a tiny seven-method run, skipping completed
results, and FDR aggregation/missing-replicate handling. The tiny sampler tests
are correctness checks of the runner, not new convergence diagnostics.

Local validation on 2026-10-07: all 33 tests passed, including both SENS variants
and an EPB/MOSEK fit. Batched/restarted final sampler states and the following RNG
draws matched the native unbroken runs exactly. Polya p-values matched exactly;
Normal-DP p-values matched to numerical precision. Preflight also passed locally.
Actual Slurm submission and compute-node dependencies still need checking on the
cluster; no cluster jobs have been launched from the laptop.
