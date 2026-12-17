# PCES

PCES is a Python solver for robust binary optimization with signed scores and
grouped failures. A feasible decision earns a protected score and one net score
per group. For a given failure budget, the solver maximizes the utility left
after losing up to that many groups. It returns a decision when available,
objective bounds, the execution route and the status of the optimality proof.

## Run an example

Use Python 3.11 from the directory containing this file. The solver and the
offline checks use only the standard library. No installation is needed.

```console
python -B -S -m pces examples/tradeoff.json --budget 1
```

The example returns the optimal objective 4 with equal lower and upper bounds.
See the [API guide](docs/API.md) for model fields, multi-budget sessions and
the interpretation of resource-limited results.

## Check the distribution

```console
python -B -S tools/check_all.py
```

This verifies file and input hashes, runs the solver and zero-budget tests,
checks mathematical identities, recomputes the recorded benchmark statistics
and replays the bundled primary, batch and sensitivity decisions.

For individual checks, run these commands from the same directory.

| Command | Scope |
|---|---|
| `python -B -S tools/verify.py` | File integrity and frozen model identities |
| `python -B -S tools/verify_results.py` | Schedule, raw timings, paired controls, intervals and replay diagnostics |
| `python -B -S tools/check_decisions.py` | Original constraints, threshold duality and cross-evaluation of feasible decisions |

## Run the benchmarks

Use the [reproduction guide](REPRODUCING.md) to set up the [locked Windows environment](tools/unified.lock),
prepare inputs, time the methods and audit a fresh run. The solver itself has no
dependency on the third-party comparison solvers. Outputs from local runs go under `work/`.

| Scope | Models | Primary models | Timed calls | Budget queries | Input source |
|---|---:|---:|---:|---:|---|
| `public` | 221 | 27 | 4,756 | 4,810 | Bundled scores and synthetic generators |
| `full` | 329 | 45 | 7,564 | 7,738 | Five UCI archives |
| `gas` | 36 | 9 | 1,254 | 1,314 | Gas archive |

The public and Gas scopes are subsets of the full protocol. The independent
Gas replay measures stability. Its timings are kept separate. The comparison
of PCES, SCIP-local and SCIP-local with the shared certificate uses observations
from the primary schedule. No calls are counted twice.

## Project files

- [Solver](pces) and [examples](examples) cover automatic solving, profile queries and conditioning.
- [Experiments](experiments/README.md) lists the algorithms, repetitions and stopping rules.
- [Inputs](data/README.md) explains the score arrays and model fingerprints.
- [Benchmark records](evidence/README.md) describes the measurement files, units and metric names.
- [Data sources](DATA_SOURCES.md) lists dataset attribution and distribution conditions. HAR and Gas record-level data, derived models and decisions stay local.
- [License](LICENSE) covers the software.
