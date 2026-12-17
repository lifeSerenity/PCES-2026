# PCES API

PCES uses one compiler and one recovery implementation. Automatic solving, complete-profile queries, bounded search and cutset conditioning are execution modes of this implementation.

## Run from the repository root

Python 3.11 or later is required. The core has no third-party dependencies.

```console
python -m pces examples/tradeoff.json --budget 1
python -m pces --help
```

## Input model

The input is a dictionary with `instance` and `spec` fields. Binary variable indices run from zero to `n-1`. All coefficients, offsets and finite row bounds must be Python integers. Floating-point and Boolean coefficients are rejected.

```python
payload = {
    "instance": {
        "name": "example", "n": 2, "b": [4, 2], "base_offset": 0,
        "sources": [
            {"name": "sensor", "scope": [0, 1], "coeff": [-1, 3], "offset": 0}
        ],
        "constraints": [
            {"name": "choose", "scope": [0, 1], "coeff": [1, 1], "lb": 1, "ub": 1}
        ],
    },
    "spec": {"source_groups": ["group0"], "budget": 1},
}
```

`b` is the protected utility. `source_groups` assigns every source to a nonempty group ID. Each group's utility is its summed source offsets and linear contributions. For a decision `x`, PCES subtracts the largest `budget` positive group utilities from nominal utility. A negative group contribution is never withdrawn by the maximizing-loss adversary. The budget is an integer between zero and the number of groups.

The automatic and profile modes require each connected constraint component to involve at most one uncertain group. Components with only protected utility are allowed. The validator freezes a copy of the model, so later changes to the caller's dictionary do not alter an existing session. Unsupported cross-group components require explicit conditioning or another solver.

## Automatic solve and reuse

```python
from pces import Limits, solve, prepare, solve_many

result = solve(payload, budget=1, limits=Limits(time_limit=2.0))
session = prepare(payload, limits=Limits(time_limit=2.0))
results = [session.solve(budget) for budget in (0, 1)]
batch = solve_many(payload, [0, 1], limits=Limits(time_limit=2.0))
```

`solve` includes validation, local compilation, routing, decision recovery and audit in `wall_seconds`. Its default policy combines cheap certificates, a bounded profile probe, search, and time-reserved complete compilation. Reservation is enabled by default. The routing policy decides when to use the reservation.

`prepare` performs local compilation and returns a mutable `Session`. Each subsequent `Session.solve` has its own time guard. Its `wall_seconds` excludes the earlier preparation. `local_seconds` records that cost. Local tables, a completed profile, and the stopped-probe reason may be reused. Incumbents and search bounds are recomputed for the requested budget. A session is sequential and is not thread-safe.

`solve_many` uses one shared time guard for preparation and all requested budgets. `status="completed"` means every query was processed. Inspect `all_optimal` and each query result to determine whether every optimum was certified. A stopped batch retains completed query records.

For budget zero, a fresh automatic session takes the nominal maximizers from the local tables. It reports the largest positive load of the selected decision as the threshold, or zero if all loads are nonpositive. The query avoids building group profiles. If an index is already cached, the session can answer budget zero from that index.

The main automatic options are `max_search_nodes=50000`, `mitm=True`, `profile_probe=True`, `profile_fallback=True`, and `fast=True`. `profile_fallback=False` is the same-code reservation ablation. `fast=False` selects generic binary enumeration for a local-compilation ablation.

## Complete profiles and explicit modes

```python
from pces import compile_profile, solve_profile, solve_many_profile
from pces import solve_search, solve_lazy, solve_conditioned

profile = compile_profile(payload, limits=Limits(time_limit=2.0))
value, threshold = profile.query_value(1)
recovered = profile.solve(1)
direct = solve_profile(payload, budget=1)
many = solve_many_profile(payload, [0, 1], value_only=False)
searched = solve_search(payload, budget=1)
lazy = solve_lazy(payload, budget=1)
conditioned = solve_conditioned(payload, budget=1, max_cutset=4)
```

`compile_profile` returns a `Prepared` object after complete compilation. `query_value` evaluates the stored support curve. `Prepared.solve` also reconstructs the full binary decision and audits it against original rows and sources. Warm queries do not repeat compilation. The direct `Prepared` query methods do not enforce a new wall-clock deadline. Batch wrappers check their shared guard between queries.

`solve_profile` compiles and solves once. `solve_many_profile(..., value_only=True)` returns certified values without recovered decisions. `solve_search` requests bounded search explicitly. `solve_lazy` refines group profiles as needed. `solve_conditioned` enumerates a supplied or discovered small cutset, solves each conditioned branch with the integrated policy, and combines valid branch bounds. Finding a small cutset does not guarantee a speed advantage.

`prepare` and `compile_profile` raise `ResourceLimit`, `Infeasible`, or `Unsupported` when construction cannot finish. One-call wrappers report these outcomes in their result dictionary. Invalid schemas, budgets and flags raise errors.

## Results and certificates

Every public solve result identifies `method="pces"`, an `execution_mode`, and an `execution_route`. The route describes the path actually taken.

| Status | Meaning |
|---|---|
| `optimal` | A recovered feasible decision and matching integer lower and upper bounds certify the optimum. |
| `FEASIBLE_LIMIT` | A feasible incumbent was retained when a limit was reached. The interval remains open. |
| `RESOURCE_LIMIT` | A resource guard stopped the call. Inspect the returned bounds and whether `x` is present. |
| `infeasible` | Infeasibility was established for the model. |
| `UNSUPPORTED` | The requested mode does not support the detected structure. |
| `optimal_value` | A profile batch requested values without decisions. |
| `completed` | A batch processed all requests. Inspect its per-query statuses. |

For a feasible result, `objective` is the audited utility of `x`, and `lower_bound` is a feasible lower bound for this maximization problem. `upper_bound` is a valid upper bound. `absolute_gap` is their difference when both exist. `proves_optimality` can also indicate certified infeasibility. Check the status and the decision together. A null incumbent is not a feasible zero-valued decision.

Use `audit` to repeat the original-model check independently.

```python
from pces import audit, validate_and_freeze
if result.get("x") is not None:
    assert audit(validate_and_freeze(payload), result["x"], 1) == result["objective"]
```

## Resource controls

| `Limits` field | Default |
|---|---:|
| `time_limit` | 60 seconds |
| `max_component_states` | 1,000,000 |
| `max_component_nodes` | 2,000,000 |
| `max_profile_states` | 2,000,000 |
| `max_merge_candidates` | 2,000,000 |
| `max_events` | 2,000,000 |

Set `time_limit=None` to disable the time guard. Guards are cooperative. A running Python operation or final audit may cross the nominal cutoff. The experimental supervisor separately records a hard-stop outcome. Logical-state counters measure work and storage in algorithmic units. Large local enumeration or group profiles can make a structurally supported model expensive.

The CLI exposes the same choices through `--mode auto|profile|search|lazy|conditioned|batch|profile-batch`. Use `--no-profile-fallback` for the reservation ablation, `--generic` for generic local enumeration, and `--help` for the complete options.
