"""Small variable cutset extension with exact substitution and bounded exits."""
from itertools import product
from time import perf_counter

from .compiler import (Guard, Infeasible, Limits, LocalCache, ResourceLimit,
                       Unsupported, components, effective_constraints)
from .model import audit, condition, nominal_upper_bound
from .solver import _model, _prepare_model, _stopped
from .metadata import result_metadata


def articulation_candidates(model, excluded, guard=None):
    """Iterative Tarjan DFS on the variable/constraint incidence graph.

    Hyperedges remain factor nodes; no quadratic clique expansion is needed.
    Only variable articulation points can be conditioned.
    """
    rows=effective_constraints(model)
    adj=[[] for _ in range(model.n+len(rows))]
    for j,c in enumerate(rows):
        if guard and j % 256 == 0:
            guard.check()
        factor=model.n+j
        for v,a in zip(c.scope,c.coeff):
            if a and v not in excluded:
                adj[v].append(factor);adj[factor].append(v)
    size=len(adj);disc=[-1]*size;low=[0]*size;parent=[-1]*size
    children=[0]*size;points=set();clock=0
    for root in range(size):
        if disc[root]>=0 or not adj[root]:continue
        disc[root]=low[root]=clock;clock+=1
        stack=[(root,iter(adj[root]))]
        while stack:
            if guard and clock % 256 == 0:guard.check()
            u,it=stack[-1]
            v=next(it,None)
            if v is None:
                stack.pop();par=parent[u]
                if par<0:
                    if children[u]>1:points.add(u)
                else:
                    low[par]=min(low[par],low[u])
                    if parent[par]>=0 and low[u]>=disc[par]:points.add(par)
                continue
            if disc[v]<0:
                parent[v]=u;children[u]+=1
                disc[v]=low[v]=clock;clock+=1;stack.append((v,iter(adj[v])))
            elif v!=parent[u]:low[u]=min(low[u],disc[v])
    return {v for v in points if v<model.n}, [len(adj[v]) for v in range(model.n)]


def find_cutset(model, max_size=4, max_candidates=128, guard=None):
    if type(max_size) is not int or max_size < 0 or type(max_candidates) is not int or max_candidates < 1:
        raise ValueError('invalid cutset limits')
    fixed = set()
    for step in range(max_size + 1):
        if guard:
            guard.check()
        _, bad = components(model, frozenset(fixed), require_support=False)
        if not bad:
            return tuple(sorted(fixed))
        if step == max_size:
            break
        candidates = sorted({v for vs, owners in bad for v in vs})
        # Prioritize variables directly shared by several nonzero aggregate rows.
        support = {}
        for row in model.rows:
            for v, a in row:
                support[v] = support.get(v, 0) + 1
        articulation, degree = articulation_candidates(model, fixed, guard)
        candidates.sort(key=lambda v: (-int(support.get(v,0)>1),
                                       -int(v in articulation), -degree[v], -support.get(v,0), v))
        best = None
        for v in candidates[:max_candidates]:
            if guard:
                guard.check()
            _, residual = components(model, frozenset(fixed | {v}), require_support=False)
            score = sum(len(vs) * (len(owners)-1) for vs, owners in residual)
            key = score, -support.get(v, 0), v
            if best is None or key < best:
                best = key
            if score == 0:
                break
        fixed.add(best[-1])
    raise Unsupported('no_certified_cutset_within_search_limits')


@result_metadata('conditioned')
def solve_conditioned(payload, *, budget=None, cutset=None, max_cutset=4,
                      max_search_candidates=128, limits=Limits(), max_branches=None,
                      prune=True, fast=True, cache_states=100_000, engine="auto", max_search_nodes=50000, mitm=True):
    if engine not in ('auto','profile','search'):raise ValueError('invalid engine')
    if max_branches is not None and (type(max_branches) is not int or max_branches < 0):
        raise ValueError('invalid max_branches')
    if type(prune) is not bool or type(fast) is not bool:
        raise ValueError('prune and fast must be boolean')
    start = perf_counter(); model = None
    try:
        model = _model(payload)
        gamma = model.default_budget if budget is None else budget
        model.check_budget(gamma)
        guard = Guard(limits, start); guard.check()
        if cutset is None:
            cutset = find_cutset(model, max_cutset, max_search_candidates, guard)
        else:
            cutset = tuple(cutset)
            if len(set(cutset)) != len(cutset) or any(type(v) is not int or not 0 <= v < model.n for v in cutset):
                raise ValueError('invalid cutset variables')
            if type(max_cutset) is not int or max_cutset < 0 or len(cutset) > max_cutset:
                raise ValueError('cutset exceeds max_cutset')
            _, bad = components(model, frozenset(cutset), require_support=False)
            if bad:
                raise Unsupported('provided_cutset_does_not_certify_support')
        # Branches are generated lazily. The root nominal bound covers unvisited branches.
        root_upper = nominal_upper_bound(model)
        incumbent = incumbent_x = None
        unresolved = []
        completed = pruned = visited = infeasible = 0
        cache = LocalCache(cache_states)
        reason = None
        for bits in product((0, 1), repeat=len(cutset)):
            if max_branches is not None and visited >= max_branches:
                unresolved.append(root_upper); reason = 'branch_limit'; break
            try:
                guard.check()
            except ResourceLimit as exc:
                unresolved.append(root_upper); reason = str(exc); break
            fixed = dict(zip(cutset, bits))
            submodel, remaining = condition(model, fixed)
            visited += 1
            branch_upper = nominal_upper_bound(submodel)
            if incumbent is not None and branch_upper <= incumbent:
                pruned += 1; continue
            try:
                branch_guard = Guard(limits, start, deadline=guard.deadline)
                if engine=='profile':
                    prepared = _prepare_model(submodel, branch_guard, prune, fast, cache)
                    branch_guard.check();result = prepared.solve(gamma)
                else:
                    from .automatic import Session
                    session=Session(submodel,limits=limits,fast=fast,guard=branch_guard,cache=cache)
                    result=session.solve(gamma,strategy=engine,max_search_nodes=max_search_nodes,mitm=mitm,guard=branch_guard)
                if result['status']=='infeasible':infeasible+=1;continue
                if result['status']!='optimal':
                    unresolved.append(result['upper_bound']);reason=result.get('reason')
                if result['x'] is None:continue
                x = [0] * model.n
                for v, bit in fixed.items():
                    x[v] = bit
                for v, bit in zip(remaining, result['x']):
                    x[v] = bit
                value = audit(model, x, gamma)
                if value != result['objective']:
                    raise ArithmeticError('conditional/original objective mismatch')
                if incumbent is None or value > incumbent:
                    incumbent, incumbent_x = value, x
                completed += int(result['status']=='optimal')
            except Infeasible:
                infeasible += 1
            except ResourceLimit as exc:
                unresolved.append(branch_upper); reason = str(exc)
            except Unsupported as exc:
                raise ArithmeticError('certified cutset produced unsupported branch') from exc
        unresolved = [ub for ub in unresolved if incumbent is None or ub > incumbent]
        upper = max(unresolved + ([incumbent] if incumbent is not None else []), default=None)
        if unresolved:
            status = 'FEASIBLE_LIMIT' if incumbent is not None else 'RESOURCE_LIMIT'
        else:
            status = 'optimal' if incumbent is not None else 'infeasible'
            reason = None
        return dict(status=status, reason=reason, method='pces',
                    objective=incumbent, x=incumbent_x, lower_bound=incumbent, upper_bound=upper,
                    absolute_gap=None if incumbent is None or upper is None else upper-incumbent,
                    proves_optimality=status in ('optimal','infeasible'), cutset=list(cutset),
                    branch_count=1 << len(cutset), visited_branches=visited, solved_branches=completed,
                    infeasible_branches=infeasible, bound_pruned_branches=pruned,
                    unresolved_bounds=len(unresolved), local_cache_hits=cache.hits,
                    cache_states=cache.size, wall_seconds=perf_counter()-start)
    except (Infeasible, ResourceLimit, Unsupported) as exc:
        return dict(_stopped(exc, start, model), method='pces')
