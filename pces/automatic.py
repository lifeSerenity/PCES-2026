"""Single-budget structural routing with cheap, independently audited certificates."""
from time import perf_counter
from .compiler import Guard,Limits,ResourceLimit,Unsupported,Infeasible,compile_locals,write_free
from .model import audit
from .solver import _model,_stopped,_prepare_model
from .search import robust_value,search_local
from .metadata import result_metadata


def cheap_certificate(model,local,budget,guard):
    bounds=[];extremes=[];score=0
    for gid,ids in enumerate(local.group_components):
        if gid%256==0:guard.check()
        pa=pb=0;qa=qb=model.offsets[gid]
        for cid in ids:
            opt=local.options[cid];pa+=opt.p[0];qa+=opt.q[0];pb+=opt.p[-1];qb+=opt.q[-1]
        bounds.append(pb+qb-pa);score+=pa;extremes.append(((pa,qa,0),(pb,qb,-1)))
    base=model.base+local.free_score;upper,t=robust_value(base,score,bounds,budget)
    selected=[];p=0;loads=[]
    for choices in extremes:
        # At zero budget take the nominal maximizer. Its actual load may
        # exceed the virtual load V_max - P_max, even if the latter is zero.
        chosen = choices[1] if budget == 0 else max(choices, key=lambda e: e[0] + min(e[1], t))
        p+=chosen[0];loads.append(chosen[1]);selected.append(chosen[2])
    value,actual_t=robust_value(base,p,loads,budget)
    if budget == 0:
        t = actual_t
        if value != upper:
            raise ArithmeticError('zero-budget nominal witness did not close the upper bound')
    if value>upper:raise ArithmeticError('cheap bound below feasible value')
    x=[0]*model.n;write_free(local,x)
    for gid,ids in enumerate(local.group_components):
        for cid in ids:
            mask=local.options[cid].masks[selected[gid]]
            for pos,v in enumerate(local.components[cid].variables):x[v]=(mask>>pos)&1
    return value,upper,x,t


from dataclasses import replace
from .search import LocalSearch

class Session:
    """Sequential reusable session. Only budget-independent structures are cached."""
    def __init__(self,payload,*,limits=Limits(),fast=True,guard=None,cache=None):
        if type(fast) is not bool:raise ValueError('fast must be boolean')
        self.started=perf_counter();self.model=_model(payload);self.limits=limits;self.fast=fast
        guard=guard or Guard(limits,self.started);guard.check()
        self.local=compile_locals(self.model,guard,True,fast,cache)
        self.local_seconds=perf_counter()-self.started
        self.prepared=None;self.search_engine=None;self.probe_attempted=False
        self.probe_failure=None
        self.estimate=1
        for ids in self.local.group_components:
            product=1
            for cid in ids:product=min(10**9,product*len(self.local.options[cid].q))
            self.estimate=max(self.estimate,product)

    @result_metadata('auto')
    def solve(self,budget=None,*,max_search_nodes=50000,strategy='auto',mitm=True,profile_probe=True,
              profile_fallback=True,guard=None):
        if (strategy not in ('auto','search','profile') or type(mitm) is not bool
                or type(profile_probe) is not bool or type(profile_fallback) is not bool):
            raise ValueError('invalid strategy flags')
        if type(max_search_nodes) is not int or max_search_nodes<0:raise ValueError('invalid search node limit')
        start=perf_counter();model=self.model;local=self.local
        gamma=model.default_budget if budget is None else budget;model.check_budget(gamma)
        guard=guard or Guard(self.limits,start);cheap=None;chosen=None
        stages = []
        peak_items = 0

        def record(phase, phase_guard, began, reason=None, **counters):
            nonlocal peak_items
            peak_items = max(peak_items, phase_guard.peak_items)
            stages.append(dict(phase=phase, seconds=perf_counter()-began, reason=reason,
                               peak_requested_items=phase_guard.peak_items, **counters))

        def finish(result):
            return dict(result,method='pces',
                        strategy=chosen,forecast_max_product=self.estimate,local_statistics=local.stats,
                        local_seconds=self.local_seconds,wall_seconds=perf_counter()-start,
                        peak_logical_items=max(peak_items,guard.peak_items),routing_stages=stages,
                        reserved_compilation=profile_fallback,probe_failure=self.probe_failure)

        def profile():
            guard.check()
            if self.prepared is None:
                guard.live_base=0
                self.prepared=_prepare_model(model,guard,True,self.fast,local=local)
            guard.check()
            return {**self.prepared.statistics,**self.prepared.solve(gamma)}

        def bounded_search(search_guard, nodes):
            nonlocal cheap
            lower, upper, x, t = cheap
            began = perf_counter()
            try:
                if self.search_engine is None:
                    self.search_engine = LocalSearch(model, local, search_guard)
                result = search_local(model, local, search_guard, gamma, nodes, mitm, self.search_engine)
            except ResourceLimit as exc:
                result = dict(_stopped(exc, began, model), search_nodes=0)
            record('search', search_guard, began, result.get('reason'), nodes=result.get('search_nodes', 0))
            if result['objective'] is None or result['objective'] < lower:
                if audit(model, x, gamma) != lower:
                    raise ArithmeticError('fallback audit mismatch')
                result.update(objective=lower, x=x, lower_bound=lower, audit_calls=result.get('audit_calls', 0)+1)
            result['upper_bound'] = min(upper, result['upper_bound'])
            result['absolute_gap'] = result['upper_bound'] - result['objective']
            if result['absolute_gap'] < 0:
                raise ArithmeticError('inconsistent bounds')
            closed = result['absolute_gap'] == 0
            result.update(status='optimal' if closed else 'FEASIBLE_LIMIT', proves_optimality=closed,
                          budget=gamma, reason=None if closed else result.get('reason'))
            cheap = (result['objective'], result['upper_bound'], result['x'], t)
            return result

        try:
            guard.check()
            if self.prepared is not None or strategy=='profile':
                chosen='cached_profile' if self.prepared is not None else 'profile';return finish(profile())
            count=local.stats['component_count']
            if (strategy=='auto' and self.estimate<=4096 and gamma>0 and
                2*local.stats['exactly_one_components']<count and 4*local.stats['local_states']>5*count):
                chosen='profile_direct';return finish(profile())
            cheap=cheap_certificate(model,local,gamma,guard)
            lower,upper,x,t=cheap
            if lower==upper:
                if audit(model,x,gamma)!=lower:raise ArithmeticError('cheap audit mismatch')
                chosen='closed_form_certificate'
                return finish(dict(status='optimal',objective=lower,x=x,lower_bound=lower,upper_bound=upper,
                                   absolute_gap=0,proves_optimality=True,budget=gamma,threshold=t,audit_calls=1))
            balanced=(len(model.groups)==1 and gamma==1 and all(len(o.q)==2 and
                       2*o.p[0]+o.q[0]==2*o.p[-1]+o.q[-1] for o in local.options))
            # A profile is independent of the budget. A failed probe remains
            # relevant when a later budget skips that already-attempted probe.
            probe_failed = self.probe_failure is not None
            if (strategy=='auto' and profile_probe and not self.probe_attempted and self.estimate>4096 and
                not balanced and all(len(o.q)<=16 for o in local.options)):
                self.probe_attempted=True
                remaining=.1 if guard.deadline is None else max(0,guard.deadline-perf_counter())*.1
                pl=replace(self.limits,time_limit=min(.1,remaining),max_profile_states=min(50000,self.limits.max_profile_states),
                           max_merge_candidates=min(100000,self.limits.max_merge_candidates))
                probe_guard = Guard(pl)
                began = perf_counter()
                probe_reason = None
                try:
                    self.prepared=_prepare_model(model,probe_guard,True,self.fast,local=local)
                except ResourceLimit as exc:
                    probe_failed = True
                    probe_reason = str(exc)
                    self.probe_failure = probe_reason
                record('probe', probe_guard, began, probe_reason, time_limit=pl.time_limit,
                       storage_limit=pl.max_profile_states, candidate_limit=pl.max_merge_candidates)
                if self.prepared is not None:chosen='capped_profile_probe';return finish(profile())
            chosen='search' if strategy=='search' or self.estimate>4096 else 'profile'
            if chosen=='profile':return finish(profile())
            if (strategy=='auto' and profile_fallback and probe_failed and self.estimate > 100000
                    and guard.deadline is not None and max_search_nodes >= 128):
                began = perf_counter()
                search_deadline = began + max(0, guard.deadline-began)/4
                search_guard = Guard(guard.limits, began, deadline=search_deadline)
                first = bounded_search(search_guard, 128)
                if first['proves_optimality']:
                    return finish(first)
                chosen = 'reserved_profile'
                # The audited interval survives the phase switch. Release the range trees
                # before building group tables so the two structures do not compete for storage.
                self.search_engine = None
                began = perf_counter()
                try:
                    exact = profile()
                except ResourceLimit as exc:
                    reason = str(exc)
                    record('full_profile', guard, began, reason)
                    left_nodes = max_search_nodes - first['search_nodes']
                    if reason != 'time_limit' and perf_counter() < guard.deadline and left_nodes > 0:
                        chosen = 'reserved_profile_then_search'
                        second = bounded_search(guard, left_nodes)
                        second['search_nodes'] += first['search_nodes']
                        return finish(second)
                    return finish(dict(first, reason=reason))
                record('full_profile', guard, began, candidates=exact['pair_candidates'])
                if not first['lower_bound'] <= exact['objective'] <= first['upper_bound']:
                    raise ArithmeticError('compiled optimum outside audited search interval')
                return finish(dict(exact, search_nodes=first['search_nodes']))
            probe=min(max_search_nodes,128) if strategy=='auto' and self.estimate<=100000 else max_search_nodes
            result=bounded_search(guard,probe)
            if (strategy=='auto' and self.estimate<=100000 and not result['proves_optimality'] and
                result.get('reason')=='search_node_limit' and max_search_nodes>=128):
                chosen='search_then_profile';return finish(profile())
            return finish(result)
        except (ResourceLimit,Infeasible,Unsupported) as exc:
            result=_stopped(exc,start,model)
            if cheap is not None and isinstance(exc,ResourceLimit):
                lower,upper,x,t=cheap
                if audit(model,x,gamma)!=lower:raise ArithmeticError('limited audit mismatch')
                result.update(status='FEASIBLE_LIMIT',objective=lower,x=x,lower_bound=lower,upper_bound=upper,absolute_gap=upper-lower)
            return finish(result)


def prepare(payload,**kwargs):return Session(payload,**kwargs)

@result_metadata('auto')
def solve(payload,*,budget=None,limits=Limits(),max_search_nodes=50000,strategy='auto',fast=True,
          mitm=True,profile_probe=True,profile_fallback=True):
    start=perf_counter();model=None
    try:
        model=_model(payload);guard=Guard(limits,start)
        session=Session(model,limits=limits,fast=fast,guard=guard)
        result=session.solve(budget,max_search_nodes=max_search_nodes,strategy=strategy,mitm=mitm,
                             profile_probe=profile_probe,profile_fallback=profile_fallback,guard=guard)
        result['wall_seconds']=perf_counter()-start;return result
    except (ResourceLimit,Infeasible,Unsupported) as exc:
        return dict(_stopped(exc,start,model),method='pces')

@result_metadata('batch')
def solve_many(payload,budgets,*,limits=Limits(),fast=True,**kwargs):
    start=perf_counter();model=_model(payload);budgets=tuple(budgets)
    for gamma in budgets:model.check_budget(gamma)
    results=[];guard=Guard(limits,start)
    try:
        session=Session(model,limits=limits,fast=fast,guard=guard)
        for gamma in budgets:
            guard.check();results.append(session.solve(gamma,guard=guard,**kwargs))
        return dict(status='completed',results=results,wall_seconds=perf_counter()-start,
                    all_optimal=all(r['status']=='optimal' for r in results),requested_queries=len(budgets))
    except (ResourceLimit,Infeasible,Unsupported) as exc:
        return dict(_stopped(exc,start,model),results=results,requested_queries=len(budgets),completed_queries=len(results))

@result_metadata('search')
def solve_search(payload,**kwargs):return solve(payload,strategy='search',**kwargs)
