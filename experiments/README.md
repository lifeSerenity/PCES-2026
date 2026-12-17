# PCES experiments

Use the [runner](../tools/reproduce.py) and [reproduction instructions](../REPRODUCING.md)
from the project root. The public, full and Gas protocols contain the exact
case definitions for each scope. Fitting, freezing and timing use the same
[dependency lock](../tools/unified.lock).

## Scope

| Panel | Included | Full study | Repetitions | Purpose |
|---|---:|---:|---:|---|
| `primary` | 27 | 45 | 10 | Native solvers and exact comparators |
| `index` | 27 | 45 | 12 | Event index and linear threshold scan |
| `full` | 2 | 2 | 5 | All 9,752 Occupancy test records with persistence constraints |
| `policy` | 44 | 66 | 3 | Increasing numbers of linked choices |
| `centered` | 18 | 30 | 3 | Centered signed group loads |
| `opposed` | 12 | 20 | 3 | Opposed local margins |
| `mechanism` | 24 | 24 | 3 | Irregular, partition and quadratic instances |
| `merge` | 37 | 49 | 3 | Group compilation with identical local states |
| `batch` | 6 | 10 | 3 | Up to five budgets in a shared session |
| `coupled` | 12 | 20 | 3 | One to four linking variables |
| `sensitivity` | 12 | 18 | 1 | Score scale, quantization and grouping |
| **Total** | **221** | **329** | | |

## Methods

| Runner name | Operation |
|---|---|
| `pces` | Automatic routing with reserved profile compilation |
| `profile` | Full profile compilation with indexed queries |
| `generic` | Exhaustive local binary enumeration with `fast=False` |
| `noreserve` | Disable reserved compilation with `profile_fallback=False` |
| `no_mitm` | Disable the meet-in-the-middle balance kernel |
| `rebuild` | Start a new solve for each budget after common validation |
| `conditioned` | Verify a small cutset and solve its branches |
| `scan` | Linear threshold scan on compiled profiles |
| `scip`, `highs`, `cpsat` | Compact threshold formulations on the original model |
| `scip_local` | SCIP on compressed local tables with original-variable recovery |
| `scip_local_u0` | SCIP-local with the PCES certificate and a feasible MIP start |
| `scenario` | SCIP with separated withdrawal cuts and cut reuse across budgets |
| `bnb` | Threshold branch-and-bound adapted from Büsing et al. for compiled profiles |
| `merge`, `sss` | Pairwise Pareto merging and Successive Sweep Search (Funke et al., Algorithm 2) |

## Timing the merge and batch panels

In the merge panel both methods use the same small Cartesian merge for operand products up to 256. Larger products select the specialized merge or SSS. The recorded merge counts distinguish actual kernel invocations from shared work. The group-only experiment uses a logical storage limit of 24,000,000 and a per-merge candidate limit of 1,000,000,000,000. Timing starts after local tables have been built.

The batch panel times four methods on the same ten models, in three repetitions. A repeated budget is queried once within a batch. Each PCES variant validates once, and a fresh zero-budget query uses the nominal maximizers. SCIP reuses the original model. SCIP-Cuts also retains valid cuts and offers the preceding decision as a warm start. These 120 calls form the batch panel of the full run.

## Shared primary comparison

The primary schedule includes PCES, PCES-Profile, ThresholdScan, SCIP, HiGHS,
CP-SAT, SCIP-local, SCIP-Cuts, Threshold BnB and SCIP-local + U₀. Ten repetitions of
these methods on 45 models give 4,500 calls. The runner filters those records
to three methods for the matched comparison. Its 1,350 observations already
count toward the 7,564 calls. The lower-level study module also supports a
standalone diagnostic subset. The main runner never launches that extra run.

[SCIP-local + U₀](scip_local_u0.py) builds the same local tables as PCES.
If the certificate closes the interval, the adapter returns the audited decision.
Otherwise, it retains the upper bound and supplies a feasible starting decision
to SCIP. The [paired aggregation](matched.py) compares median times on common
completions by certificate outcome.

## Timing and verification

Each worker runs on one logical CPU with native threads limited to one.
The driver shuffles cases and method order with random seed `20261111`.
A warm-up call precedes timing. Native solver seeds, feasibility tolerances
and gap limits are recorded in [native settings](../evidence/native_settings.json).

The worker timer includes validation, construction, optimization, recovery and
the solver's own audit. Imports, file I/O, interprocess communication, the
independent replay audit and native model disposal fall outside this interval.
A batch is timed across all budgets. The merge panel starts timing after
common local compilation. Completed profiles are compared by hash and
sampled decisions are recovered and checked.

The standard internal allowance is 1.9 s for a 2 s reporting deadline.
Batch and sensitivity use 9.9 s for 10 s, coupling uses 2.9 s for 3 s, and
merge stages use 2 s. The supervisor stops an unresponsive call after
`max(30, 10 * soft_seconds)`. Its wall time is recorded separately.
A stopped call without a decision retains a valid upper bound.

A configuration counts as complete only when every repetition certifies
every requested budget by its deadline. For a pair of methods, take the
median time for each method on each common completion, divide the baseline
median by the target median and take the geometric mean of those ratios.
Repeated prefixes and variants share data. The ratios describe this fixed suite.

## Run records

Each run creates `freeze.json` with the environment, source hashes and case
list, `calls.jsonl.gz` with the raw results, `progress.json` with the latest
finished case and `completed.json` with the final count and checksum. Keep
the input directory together with its `runs` subdirectory for auditing.

For a partial check after the primary panel finishes, run the following.

```console
python -m experiments.summarize --evidence work/full/frozen --output work/partial --allow-partial
```

The [reproduction guide](../REPRODUCING.md) shows how to run and check all
panels. Keep timed runs sequential and run the untimed structural audit last.
