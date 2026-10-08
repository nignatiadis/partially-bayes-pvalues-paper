# Full simulation rerun

Uses the tested seven-method runner in `pilot/subbotin/`, extended to the original
study grid. No changes to `simulation.jl`, SENS source or the package samplers.

## Submit on the cluster

After these files are committed and pushed to `diffs`, from the cluster repository:

```sh
git pull --ff-only origin diffs
bash pilot/full_study/submit.sh
```

The existing pilot environment is reused: Julia 1.10.12, the pinned EmpirikosBNP
revision, R/HDInterval and a working MOSEK license. On a fresh checkout, first run
`bash pilot/subbotin/setup.sh`. Do not update the manifest between pilot and rerun.

The launcher validates all 50 completed pilot result files and imports small copies
into the new results directory, leaving pilot outputs untouched. It validates the
three saved laptop caches, skips completed full-study results and submits only
missing tasks, followed by a dependent summary job. Missing or incompatible pilot
results stop submission rather than silently repeating or dropping those datasets.

Defaults: pilot input `pilot/subbotin/results/`, new output
`pilot/full_study/results/`, logs `pilot/full_study/logs/`. Overrides:

```sh
PILOT_OUTPUT=/your/pilot/results STUDY_OUTPUT=/your/scratch/full-study \
    bash pilot/full_study/submit.sh --account=YOUR_ACCOUNT --partition=YOUR_PARTITION
```

There is **no array concurrency throttle**; cluster limits govern scheduling.
Each task requests one CPU, 8 GB and 12 hours, using the existing `pi-ignat` account
and `caslake` partition by default. Do not submit the old `simulations.sbatch` for
this rerun: it retains the old, shorter chain lengths.

## Grid and reuse

Exactly the original 1,000 tasks: 100 replicates of each of 10 scenarios.
All use 10,000 units, 12 observations per unit, 1,000 alternatives and effect 2.5.

| Scenario | Noise shape | True variance distribution |
| --- | --- | --- |
| 1, 2 | 1.0 (Laplace) | Dirac(1), Uniform(0.5, 2), respectively |
| 3, 4 | 1.5 | Dirac(1), Uniform(0.5, 2), respectively |
| 5, 6 | 2.0 (Gaussian) | Dirac(1), Uniform(0.5, 2), respectively |
| 7, 8 | 2.5 | Dirac(1), Uniform(0.5, 2), respectively |
| 9, 10 | 3.0 | Dirac(1), Uniform(0.5, 2), respectively |

Original task ID = `10*(seed-1) + scenario`. The data-generation RNG stream is
unchanged, including the original discarded initial block.

- Tasks 10, 20, ..., 500 reuse all seven methods from the completed pilot.
- Tasks 2 and 6 reuse both laptop PB fits; their five comparator methods still run.
- Task 10's laptop PB fits are already included in the imported pilot result.
- First submission: **950 tasks, of which 948 need new DP and Polya chains**.
- Subbotin heteroscedastic seeds 51:100 still need running, to reach the original
  100-replicate design. The pilot is included, not replaced or selectively excluded.

Each new sampler uses 100,000 warmup plus 100,000 retained sweeps. Polya inherits
the final Normal-DP state. Concentration prior is Julia `Gamma(2, 2)` in shape-scale
notation. The original depth-8 tree prior is unchanged. All seven methods, p-value
calculations, thresholds, batch storage and RNG seed rules match the pilot.
No median-constrained simulations or new Palmieri runs are included.

## Results and restart

Each scenario has its own directory, `results/scenario_N/`, with original
`method_res_TASK.jld2` filenames, chains and scenario-specific CSV summaries.
The top-level `summary.csv` and `per_replication.csv` combine scenarios with explicit
scenario, shape and variance-setting columns. FDR is mean FDP across replicates,
with Monte Carlo uncertainty calculated separately for each scenario and method.
The summary requires all 100 replicates per scenario; it does not average only
successful jobs. Null p-value calibration and retained-half PB summaries are kept.

Rerun the same submit command after resolving a failed job. Completed tasks are
excluded and incomplete chains resume from their saved RNG checkpoints. Do not
resubmit while earlier jobs are still active. See the pilot README for stale-lock
handling after a hard job kill. Cancel obsolete dependency-blocked summary jobs.

Pilot chain traces remain in the original pilot output directory; only final
result files are copied. New jobs retain traces, per-batch p-value contributions,
and rolling sampler checkpoints, not every fitted tree. The three laptop tree-fit
outputs remain saved separately for the shape figure.

## Tests and review

```sh
julia --project=. --startup-file=no --threads=1 pilot/subbotin/test.jl
julia --project=. --startup-file=no --threads=1 pilot/full_study/test.jl
```

Review `design.jl` for task mapping, `planning.jl` for validation/import/skip logic,
and `submit.sh` for submission. `run.jl` delegates to the pilot runner. The shared
pilot helpers now accept the scenario while retaining the original defaults and
cached protocol format. Tests check all 1,000 task mappings, original data streams,
laptop cache identity, missing/incompatible-result refusal, skip counts, a small
homoscedastic seven-method run, cached-PB reuse and separate scenario aggregation.

`export_cache.jl` is a laptop-only utility for creating the two additional small
cache files shipped with this setup. Do not run it on the cluster.

Local validation: all 1,055 full-study checks and all 33 original pilot checks
passed. Shell syntax checks passed. Cluster submission itself has not been run
locally; the launcher's pilot-result checks run against the actual cluster files
before submitting jobs.
