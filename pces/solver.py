"""Public eager, bounded-lazy, and reusable-budget APIs."""
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

from .model import Model, audit, nominal_upper_bound, validate_and_freeze
from .compiler import (Guard, Infeasible, Limits, ResourceLimit, Unsupported,
                       compile_group, compile_locals, profile_storage, write_free)
from .envelope import Curve, Envelope, EventAccumulator
from .metadata import result_metadata


def _model(payload):
    return payload if isinstance(payload, Model) else validate_and_freeze(payload)


def _stopped(exc, started, model=None):
    status = 'infeasible' if isinstance(exc, Infeasible) else ('UNSUPPORTED' if isinstance(exc, Unsupported) else 'RESOURCE_LIMIT')
    return dict(status=status, reason=str(exc), objective=None, x=None,
                lower_bound=None, upper_bound=None if model is None or status == 'infeasible' else nominal_upper_bound(model),
                absolute_gap=None, proves_optimality=status == 'infeasible',
                wall_seconds=perf_counter() - started)


@dataclass(frozen=True, slots=True)
class Prepared:
    model: Model
    context: object
    groups: tuple
    curve: Curve
    statistics: dict

    def query_value(self, budget):
        self.model.check_budget(budget)
        value, threshold = self.curve.query(budget)
        return self.model.base + self.context.free_score + value, threshold

    @result_metadata('profile')
    def solve(self, budget):
        """Warm query including full recovery and independent original-row audit."""
        start = perf_counter()
        expected, threshold = self.query_value(budget)
        evaluated = perf_counter()
        x = [0] * self.model.n
        write_free(self.context, x)
        direct = self.model.base + self.context.free_score - budget * threshold
        for group in self.groups:
            value, index = group.envelope.query(threshold)
            direct += value
            group.recovery.write(index, self.context.components, x)
        if direct != expected:
            raise ArithmeticError('support query disagrees with group envelopes')
        recovered = perf_counter()
        actual = audit(self.model, x, budget)
        if actual != expected:
            raise ArithmeticError('original-source objective disagrees with compiled optimum')
        end = perf_counter()
        return dict(status='optimal', objective=actual, x=x, threshold=threshold,
                    lower_bound=actual, upper_bound=actual, absolute_gap=0, proves_optimality=True,
                    budget=budget, evaluation_seconds=evaluated-start,
                    reconstruction_seconds=recovered-evaluated, audit_seconds=end-recovered,
                    query_seconds=end-start, tie_policy='deterministic_representative_not_legacy_identity')


def _prepare_model(model, guard, prune=True, fast=True, cache=None, local=None):
    start = perf_counter()
    if local is None:local = compile_locals(model, guard, prune, fast, cache)
    local_end = perf_counter()
    groups, storage = [], 0
    for gid in range(len(model.groups)):
        guard.live_base = local.stats['local_states'] + storage
        group = compile_group(model, local, gid, guard, prune)
        groups.append(group); storage += profile_storage(group)
    merge_end = perf_counter()
    guard.live_base = 0; guard.states(storage)
    curve = Curve.build((g.envelope for g in groups), guard)
    table_end = perf_counter()
    statistics = dict(local.stats, group_count=len(groups),
                      profile_states=sum(len(g.envelope.q) for g in groups),
                      pair_candidates=sum(g.pair_candidates for g in groups),
                      merge_statistics=[d for g in groups for d in g.merge_statistics],
                      potential_pairs=sum(d['possible'] for g in groups for d in g.merge_statistics),
                      skipped_pairs=sum(d['skipped'] for g in groups for d in g.merge_statistics),
                      recovery_nodes=sum(g.recovery.size for g in groups),
                      recovery_nodes_allocated=sum(g.nodes_allocated for g in groups),
                      single_state_groups=sum(len(g.envelope.q) == 1 for g in groups),
                      event_count=len(curve.points)-1, event_occurrences=curve.event_occurrences,
                      hull_points=len(curve.hull), peak_logical_items=guard.peak_items,
                      local_seconds=local_end-start, merge_seconds=merge_end-local_end,
                      envelope_seconds=table_end-merge_end, compile_seconds=table_end-start,
                      pareto_pruning=prune, exactly_one_fastpath=fast)
    # Completed recovery DAGs contain the necessary leaves. Drop local score tables.
    context = replace(local, options=(), group_components=())
    return Prepared(model, context, tuple(groups), curve, statistics)


def compile_profile(payload, *, limits=Limits(), prune=True, fast=True):
    """Compile once; exceptions identify infeasibility, unsupported structure, or limits."""
    if type(prune) is not bool or type(fast) is not bool:
        raise ValueError('prune and fast must be boolean')
    start = perf_counter()
    model = _model(payload)
    guard = Guard(limits, start); guard.check()
    prepared = _prepare_model(model, guard, prune, fast)
    return replace(prepared, statistics={**prepared.statistics, 'prepare_seconds': perf_counter()-start})


@result_metadata('profile')
def solve_profile(payload, *, budget=None, limits=Limits(), prune=True, fast=True):
    start = perf_counter(); model = None
    if type(prune) is not bool or type(fast) is not bool:
        raise ValueError('prune and fast must be boolean')
    try:
        model = _model(payload)
        gamma = model.default_budget if budget is None else budget
        model.check_budget(gamma)
        validated = perf_counter()
        guard = Guard(limits, start); guard.check()
        prepared = _prepare_model(model, guard, prune, fast)
        guard.check()
        result = prepared.solve(gamma)
        return {**prepared.statistics, **result, 'method': 'pces',
                'validation_seconds': validated-start, 'wall_seconds': perf_counter()-start}
    except (ResourceLimit, Infeasible, Unsupported) as exc:
        return dict(_stopped(exc, start, model), method='pces')


@result_metadata('profile-batch')
def solve_many_profile(payload, budgets, *, limits=Limits(), prune=True, fast=True, value_only=False):
    if any(type(flag) is not bool for flag in (prune,fast,value_only)):
        raise ValueError('prune, fast and value_only must be boolean')
    start = perf_counter()
    model = _model(payload)
    budgets = tuple(budgets)
    for gamma in budgets:
        model.check_budget(gamma)
    guard = Guard(limits, start)
    results = []
    try:
        guard.check()
        prepared = _prepare_model(model, guard, prune, fast)
        compile_end = perf_counter()
        for gamma in budgets:
            guard.check()
            if value_only:
                value, threshold = prepared.query_value(gamma)
                results.append(dict(status='optimal_value', budget=gamma, objective=value,
                                    threshold=threshold, proves_optimality=True))
            else:
                results.append(prepared.solve(gamma))
        return dict(status='completed', method='pces', value_only=value_only,
                    results=results, statistics=prepared.statistics,
                    prepare_seconds=compile_end-start, query_seconds=perf_counter()-compile_end,
                    wall_seconds=perf_counter()-start)
    except (ResourceLimit, Infeasible, Unsupported) as exc:
        return dict(_stopped(exc, start, model), method='pces', results=results,
                    completed_queries=len(results), requested_queries=len(budgets))


@dataclass(frozen=True, slots=True)
class Extreme:
    p: int
    q: int
    choices: tuple


def _extremes(model, local, gid):
    candidates = []
    ids = local.group_components[gid]
    for objective in (0, 1):
        chosen, p, q = [], 0, model.offsets[gid]
        for cid in ids:
            opt = local.options[cid]
            if objective == 0:
                i = max(range(len(opt.p)), key=lambda i: (opt.p[i], opt.p[i]+opt.q[i], -opt.masks[i]))
            else:
                i = max(range(len(opt.p)), key=lambda i: (opt.p[i]+opt.q[i], opt.p[i], -opt.masks[i]))
            p += opt.p[i]; q += opt.q[i]; chosen.append(i)
        candidates.append(Extreme(p, q, tuple(chosen)))
    pmax = candidates[0].p
    vmax = candidates[1].p + candidates[1].q
    upper = Envelope.build((vmax-pmax,), (pmax,))
    return tuple(candidates), upper


def _write_extreme(local, gid, extreme, x):
    for cid, index in zip(local.group_components[gid], extreme.choices):
        mask = local.options[cid].masks[index]
        for pos, v in enumerate(local.components[cid].variables):
            x[v] = (mask >> pos) & 1


@result_metadata('lazy')
def solve_lazy(payload, *, budget=None, limits=Limits(), max_refinements=None,
               refine_batch=8, prune=True, fast=True, adaptive_batch=True):
    """Certified bounds, including on refinement/time/storage limits.

    Uncompiled groups use min(Vmax, Pmax+t); feasible choices use two actual
    extreme assignments. A zero gap is sufficient without full compilation.
    """
    if max_refinements is not None and (type(max_refinements) is not int or max_refinements < 0):
        raise ValueError('invalid max_refinements')
    if (type(refine_batch) is not int or refine_batch < 1 or
            any(type(flag) is not bool for flag in (prune,fast,adaptive_batch))):
        raise ValueError('invalid lazy options')
    start = perf_counter(); model = None
    incumbent = incumbent_x = upper_bound = None
    refined, rounds, pair_candidates, storage, audits = 0, 0, 0, 0, 0
    bound_trace = []
    stages = {}
    local = None
    accumulator = None
    candidate_evaluations = reconstructions = 0
    merge_stats = []
    def finish(status, reason=None):
        nonlocal audits
        # Every returned incumbent is checked against ORIGINAL rows exactly once.
        if incumbent is not None:
            if audit(model,incumbent_x,gamma) != incumbent:
                raise ArithmeticError('aggregate lower bound disagrees with original-row audit')
            audits += 1
        return dict(status=status, reason=reason, method='pces', objective=incumbent,
                    x=incumbent_x, lower_bound=incumbent, upper_bound=upper_bound,
                    absolute_gap=None if incumbent is None or upper_bound is None else upper_bound-incumbent,
                    proves_optimality=status in ('optimal', 'infeasible'),
                    refined_groups=refined, refinement_rounds=rounds, pair_candidates=pair_candidates,
                    audit_calls=audits, bound_trace=bound_trace,
                    candidate_evaluations=candidate_evaluations, reconstructions=reconstructions,
                    event_builds=0 if accumulator is None else accumulator.event_builds,
                    global_sweeps=0 if accumulator is None else accumulator.snapshots,
                    adaptive_batch=adaptive_batch, merge_statistics=merge_stats,
                    local_statistics=None if local is None else local.stats,
                    wall_seconds=perf_counter()-start, **stages)
    try:
        model = _model(payload)
        gamma = model.default_budget if budget is None else budget
        model.check_budget(gamma)
        guard = Guard(limits, start); guard.check()
        local = compile_locals(model, guard, prune, fast)
        stages['local_seconds'] = perf_counter()-start
        count = len(model.groups)
        groups = [None] * count
        extremes, envelopes = [], []
        for gid in range(count):
            choices, envelope = _extremes(model, local, gid)
            extremes.append(choices); envelopes.append(envelope)
        accumulator = EventAccumulator(envelopes,guard)
        while True:
            guard.check(); guard.live_base = local.stats['local_states'] + storage
            guard.states(6 * (count-refined))
            curve = accumulator.snapshot()
            bound, threshold = curve.query(gamma)
            new_upper = model.base + local.free_score + bound
            if upper_bound is not None and new_upper > upper_bound:
                raise ArithmeticError('refinement increased upper bound')
            upper_bound = new_upper
            gaps, selected, loads = [], [], []
            protected = model.base + local.free_score
            for gid, group in enumerate(groups):
                if group is not None:
                    _, index = group.envelope.query(threshold)
                    selected.append(index)
                    protected += group.envelope.p[index]
                    loads.append(group.envelope.q[index])
                else:
                    chosen = max(extremes[gid], key=lambda e: e.p + min(e.q, threshold))
                    selected.append(chosen)
                    protected += chosen.p; loads.append(chosen.q)
                    gap = envelopes[gid].query(threshold)[0] - (chosen.p + min(chosen.q, threshold))
                    if gap > 0:
                        cost = 1
                        for cid in local.group_components[gid]:
                            cost = min(1_000_000, cost * len(local.options[cid].q))
                        gaps.append((gid, gap, cost))
            # Feasible choices on disjoint components; exact grouped objective.
            actual = protected + sum(loads) - sum(sorted((q for q in loads if q>0),reverse=True)[:gamma])
            candidate_evaluations += 1
            if incumbent is None or actual > incumbent:
                x = [0]*model.n; write_free(local,x)
                for gid,group in enumerate(groups):
                    if group is not None:
                        group.recovery.write(selected[gid],local.components,x)
                    else:
                        _write_extreme(local,gid,selected[gid],x)
                reconstructions += 1
                incumbent, incumbent_x = actual, x
            if incumbent > upper_bound:
                raise ArithmeticError('feasible objective exceeds upper bound')
            bound_trace.append(dict(round=rounds, refined_groups=refined, lower=incumbent,
                                    upper=upper_bound, threshold=threshold))
            if incumbent == upper_bound:
                return finish('optimal')
            if max_refinements is not None and refined >= max_refinements:
                return finish('FEASIBLE_LIMIT', 'refinement_limit')
            if not gaps:
                raise ArithmeticError('positive global gap without a refinable group')
            from functools import cmp_to_key
            def compare(a, b):
                delta = a[1] * b[2] - b[1] * a[2]
                return -1 if delta > 0 else (1 if delta < 0 else ((a[0] > b[0]) - (a[0] < b[0])))
            gaps.sort(key=cmp_to_key(compare))
            batch = min(len(gaps),refine_batch*(1 << rounds)) if adaptive_batch else refine_batch
            take = batch if max_refinements is None else min(batch, max_refinements-refined)
            for gid, gap, cost in gaps[:take]:
                guard.check(); guard.live_base = local.stats['local_states'] + storage
                group = compile_group(model, local, gid, guard, prune)
                accumulator.replace(gid,group.envelope)
                groups[gid] = group; envelopes[gid] = group.envelope
                merge_stats.extend(group.merge_statistics)
                storage += profile_storage(group); pair_candidates += group.pair_candidates; refined += 1
            rounds += 1
    except (ResourceLimit, Infeasible, Unsupported) as exc:
        if isinstance(exc, Infeasible):
            return finish('infeasible', str(exc))
        if upper_bound is None and model is not None:
            upper_bound = nominal_upper_bound(model)
        return finish('FEASIBLE_LIMIT' if incumbent is not None else
                      ('UNSUPPORTED' if isinstance(exc, Unsupported) else 'RESOURCE_LIMIT'), str(exc))
