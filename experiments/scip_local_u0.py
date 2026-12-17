"""SCIP-local with the final PCES extreme-response shortcut for one query."""
from time import perf_counter

from experiments.comparators import Native, compressed_model
from pces.automatic import Session, cheap_certificate
from pces.compiler import ResourceLimit, write_free
from pces.model import audit
from pces.solver import _stopped


def skips_certificate(session, budget):
    stats = session.local.stats
    count = stats['component_count']
    return (session.estimate <= 4096 and budget > 0
            and 2 * stats['exactly_one_components'] < count
            and 4 * stats['local_states'] > 5 * count)


def start_from_candidate(engine, local, mapping, candidate, budget, value):
    masks = [
        sum(candidate[v] << pos for pos, v in enumerate(component.variables))
        for component in local.components
    ]
    bits = [
        int(local.options[cid].masks[state] == masks[cid])
        for cid, state in mapping
    ]
    if audit(engine.m, bits, budget) != value:
        raise ArithmeticError('compressed MIP start changed the audited utility')
    loads = [
        offset + sum(weight * bits[v] for v, weight in row)
        for offset, row in zip(engine.m.offsets, engine.m.rows, strict=True)
    ]
    positive = sorted((max(0, q) for q in loads), reverse=True)
    threshold = positive[max(0, budget - 1)] if positive else 0
    solver = engine.s
    solution = solver.createOrigSol()
    for variable, bit in zip(engine.x, bits, strict=True):
        solver.setSolVal(solution, variable, bit)
    solver.setSolVal(solution, engine.t, threshold)
    for variable, q in zip(engine.z, loads, strict=True):
        solver.setSolVal(solution, variable, max(0, q - threshold))
    if not solver.addSol(solution):
        raise ArithmeticError('SCIP did not store the feasible certificate candidate')


def recover_native(model, local, mapping, bits, budget, objective):
    x = [0] * model.n
    write_free(local, x)
    for bit, (cid, state) in zip(bits, mapping, strict=True):
        if bit:
            mask = local.options[cid].masks[state]
            for pos, v in enumerate(local.components[cid].variables):
                x[v] = (mask >> pos) & 1
    if audit(model, x, budget) != objective:
        raise ArithmeticError('compressed native recovery changed the objective')
    return x


def query(model, budget, guard, deadline):
    started = perf_counter()
    outcome = 'not_run'
    lower = upper = candidate = None
    engine = None
    accepted_start = False
    try:
        session = Session(model, guard=guard)
        local = session.local
        if skips_certificate(session, budget):
            outcome = 'skipped'
        else:
            lower, upper, candidate, threshold = cheap_certificate(model, local, budget, guard)
            if audit(model, candidate, budget) != lower:
                raise ArithmeticError('extreme-response candidate audit mismatch')
            outcome = 'closed' if lower == upper else 'open'
            if outcome == 'closed':
                result = dict(status='optimal', objective=lower, x=candidate, lower_bound=lower,
                              upper_bound=upper, absolute_gap=0, proves_optimality=True,
                              threshold=threshold, certificate_outcome=outcome,
                              certificate_lower=lower, certificate_upper=upper,
                              mip_start_accepted=False)
                return result, None

        transformed, _, mapping = compressed_model(model, guard, local=local)
        engine = Native(transformed, 'scip')

        def mip_start():
            nonlocal accepted_start
            start_from_candidate(engine, local, mapping, candidate, budget, lower)
            accepted_start = True

        guard.check()
        result = engine.solve(budget, deadline - perf_counter(),
                              mip_start=mip_start if candidate is not None else None)
        if result['upper_bound'] is None:
            raise ArithmeticError('SCIP declared a frozen compressed model infeasible')
        if result['x'] is not None:
            result['x'] = recover_native(model, local, mapping, result['x'], budget, result['objective'])
    except ResourceLimit as exc:
        result = _stopped(exc, started, model)

    if lower is not None:
        if result['objective'] is None or result['objective'] < lower:
            result.update(objective=lower, lower_bound=lower, x=candidate)
        result['upper_bound'] = min(result['upper_bound'], upper)
        result['absolute_gap'] = result['upper_bound'] - result['lower_bound']
        if result['absolute_gap'] < 0:
            raise ArithmeticError('inconsistent SCIP and extreme-response bounds')
        if result['absolute_gap'] == 0:
            result.update(status='optimal', proves_optimality=True, reason=None)
        elif result['status'] == 'RESOURCE_LIMIT':
            result['status'] = 'FEASIBLE_LIMIT'
    result.update(certificate_outcome=outcome, certificate_lower=lower,
                  certificate_upper=upper, mip_start_accepted=accepted_start)
    return result, engine.s if engine else None

