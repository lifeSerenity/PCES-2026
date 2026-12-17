# Reproduction guide

All commands start at the repository root. Work in a clean extraction and use a new
run name for each measurement. Local runs can contain restricted data. Do not distribute
the `work/` directory or commit it to a repository.

## Offline verification

```console
python -B -S tools/check_all.py
```

Use CPython 3.11 or later. No installation or downloads are required. The checks include
the 27 public primary optima, 29 distinct public batch queries, the zero-budget route
and the public sensitivity comparisons. The timing checks recompute the comparisons
from stored observations. A new timing run is a separate operation.

## One environment for reconstruction and timing

The reference machine ran 64-bit Windows, CPython 3.11.17 and an Intel Core i5-14600K.
Use a 64-bit CPython 3.11 installation on Windows, preferably the same patch level.
In PowerShell, start with that interpreter on PATH.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r tools/unified.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -s -m experiments.study smoke --output work/smoke
```

The smoke test checks all 17 methods on a small instance. The lock pins Windows wheels
for the score pipeline and the solver adapters. Use this same interpreter for every
command below. Other Python patch levels can change fitted arrays. The runner
checks the splits and score files before accepting the model hashes.

## Run on bundled data

```powershell
.\.venv\Scripts\python.exe -B -s tools/reproduce.py --scope public --run public
```

This command rebuilds the public models, checks decisions, runs the 11 panels in
sequence and generates the reports. No external data are needed for this scope.

## Rebuild score inputs from UCI

Read [source attribution and distribution restrictions](DATA_SOURCES.md). Place
the unmodified ZIP files from the links in [the manifest](data/score_manifest.json)
under `raw/` with the names `room.zip`, `occupancy.zip`, `banknote.zip`, `har.zip`
and `gas.zip`. The same procedure accepts a different directory via `--raw-dir`.
For an explicit UCI download, add `--download` to the input preparation command.
Without that flag the runner uses local inputs only.

```powershell
.\.venv\Scripts\python.exe -B -s tools/reproduce.py --scope full --run full --raw-dir raw --inputs-only
.\.venv\Scripts\python.exe -B -S tools/check_all.py --inputs work/full/frozen
```

Expected full-scope checks include 30 score arrays, 329 model hashes, 45 primary optima,
49 distinct batch budgets across ten models and 18 sensitivity cases. Each primary solution is checked
against the threshold identity. Split indices and array members are checked
independently of ZIP timestamps. A different source hash, split or model stops the
reconstruction. Inspect the named dataset and the installed dependencies before retrying.

## Time and audit the full benchmark

```powershell
.\.venv\Scripts\python.exe -B -s tools/reproduce.py --scope full --run full --run-prepared
.\.venv\Scripts\python.exe -B -s tools/reproduce.py --scope full --run full --audit-only
```

The prepared run reuses verified inputs. The first command times every panel exactly
once and calculates the reports. The optional second command repeats the audit in
a separate report directory without replacing measurements. For a single-step run,
use `--scope full --run another_name --raw-dir raw` without either stage flag.

The primary panel already includes the certificate-sharing control. The runner computes
the matched summary by selecting the three methods from these calls. Do not add a
second primary run to the totals. The batch panel includes all ten multi-budget models.
The [protocol](experiments/protocol_full.json) defines the exact order of methods
before shuffling, budgets and limits.

## Independent Gas replay

```powershell
.\.venv\Scripts\python.exe -B -s tools/reproduce.py --scope gas --run replay --raw-dir raw --compare-with full
```

This command refits Gas, runs its six panels and compares the observations to the
completed full run named `full`. It reports differences in `work/replay/report/gas_comparison.json`.
Omit `--compare-with full` for a standalone run. The supplied comparison data are in
[evidence/gas](evidence/gas). Time-limited bounds may change across repetitions.
Check lower and upper bounds against known optima, and distinguish proof status
from return by the deadline.

## Reading fresh output

Each run retains its environment, preparation receipts, model archive and per-panel
records under its own directory. The main reports are in `work/<name>/report/`.

| File | Interpretation |
|---|---|
| `audit.json` | Input and code checks, unique call counts, interval validation and deadline misses |
| `summary.json` | Per-configuration and per-panel times, ratios and routes |
| `structure.json` | Untimed compilation checks and measured work counters |
| `matched_summary.json` | Shared primary observations grouped by certificate outcome |
| `metrics.json` | Named statistics and input diagnostics for the panels in this run |

Repeat times are wall-clock measurements. Compare inputs and certified objectives
before interpreting runtime changes. The runner limits numerical-library threads,
fixes the Python hash seed and pins workers to the first available logical CPU.
Keep concurrent workloads low. If a run is interrupted, retain its logs and use
a fresh name for a complete rerun.
