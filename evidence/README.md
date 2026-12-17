# Benchmark records

The full schedule is defined in [protocol_full.json](../experiments/protocol_full.json).
The [provenance manifest](provenance.json) records the solver and experiment checksums,
dependencies, platform, random seeds and digests of the local measurement archives.
Run `python -B -S tools/verify_results.py` from the project root to check the exported
measurements without invoking a solver.

## Identifiers and units

One timed call is identified by `case_id`, `method` and zero-based `repeat`. A query adds
`budget`. Group merges return profiles without budget queries. All queries within a batch
share one wall-clock time. Use `repeats.csv` to sum times. A batch duration appears on
each query row for lookup.

An eligible configuration requires proof of optimality for every requested budget in
every repetition by the reporting deadline. Runtimes are untruncated seconds unless a
field specifies milliseconds. For a method pair, use the common eligible configurations,
take the median time of each method on each configuration, then take the geometric mean
of their ratios. A ratio above one favors the denominator. The field `faster` counts
configurations where the denominator has the shorter median time. Missing values indicate
unavailable quantities, including a lower bound when no feasible witness was found.

## Stored observations

| File | Contents |
|---|---|
| [repeats.csv](repeats.csv) | Call order, times, completion, certificate status, accepted starts and merge hashes |
| [queries.csv](queries.csv) | Objective, bounds, native status and deadline flag for each budget query |
| [batch_queries.csv](batch_queries.csv) | Per-budget execution routes, bounds and cut counts |
| [panels.csv](panels.csv) | Configuration counts, timing statistics and pairwise comparisons by panel |
| [summary.json](summary.json) | Measured times by repetition, route counts, intervals and grouped statistics |
| [audit.json](audit.json) | Cross-method references, validation counts and audit coverage |
| [structural_audit.json](structural_audit.json) | State sizes, pair candidates and search work |
| [paired_configurations.csv](paired_configurations.csv) | Median times and eligibility of the three primary control methods |
| [matched_summary.json](matched_summary.json) | Shared observations grouped by certificate outcome |
| [native_settings.json](native_settings.json) | Native solver seeds, tolerances and limits |
| [gas/paired_queries.csv](gas/paired_queries.csv) | Main and replay intervals aligned by query key |
| [gas/replay_check.json](gas/replay_check.json) | Completion, objective and interval comparisons from the independent replay |

## Derived metrics

[metrics.json](metrics.json) groups measurements by operation. The same field names
are used in local reports. Only available panels contribute metrics.

| Field | Meaning |
|---|---|
| `primary_comparison` | Completion and relative runtime of every scheduled primary method, including the certificate control |
| `primary_by_dataset` | Geometric mean ratios by dataset |
| `native_solver_runtime` | Paired median times in milliseconds on common completions |
| `structural_statistics` | Binary model sizes, local options, nontrivial components, merge candidates and search nodes |
| `execution_routes` | Counts by PCES route and median call time in milliseconds |
| `certificate_comparison` | Pairwise ratios for each observed certificate outcome and all primary configurations |
| `full_scale_evaluation` | Withdrawal budget, certified optimum and per-method median times by group width |
| `deadline_reliability` | Completion, maximum elapsed time, relative interval width, absent incumbents and late calls |
| `policy_complexity` | Completion and median time across completed models by block width |
| `multi_budget_comparison` | End-to-end batch performance, including construction and recovery |
| `budget_geometry` | Budget values, certified utilities and slopes between successive queries |
| `cutset_conditioning` | Conditioned and native solver times by linking-variable count |
| `index`, `bnb_vs_profile`, `merge` | Index, threshold search and group-merge comparisons |
| `threshold_duality` | Per-model threshold, excess, nominal utility and worst-case loss for a certified primary decision |
| `sensitivity_analysis` | Reference and variant optima, utility on the reference model and changed actions |
| `reference_decision_scores` | Reference decisions evaluated under each perturbed model |

## Interpreting validation

The matched comparison filters the original primary calls. Check `matched_subset_calls`
for the number selected and `unique_timed_calls` for the total. The independent
Gas replay uses its own schedule. A time limit can change the final dual bound even
with equal incumbents. The Gas diagnostics compare both endpoints and proof status.

The offline verifier checks the timing grids, interval consistency and aggregate
identities. It can compare a solution against an original model only when the model
is available. Run `python -B -S tools/check_decisions.py` for bundled inputs, or supply
`--inputs work/full/frozen` after [rebuilding the full inputs](../REPRODUCING.md).
The decision replay recomputes the threshold identity and evaluates both solutions
on both models for each perturbation. Different decisions can tie under one scoring
rule and yield different utilities under another.
