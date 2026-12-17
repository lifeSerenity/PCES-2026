"""Matched exact threshold scan and strengthened native threshold adapters.

Native floating proofs retain solver tolerances. Every witness is integer-audited.
"""
from __future__ import annotations

import math
from time import perf_counter
from pces.model import audit, nominal_upper_bound, validate_and_freeze
from pces.compiler import Guard, Limits, ResourceLimit, compile_locals, compile_group, write_free


class ThresholdScan:
    def __init__(self, model, guard):
        self.model = model
        self.local = compile_locals(model, guard)
        self.groups = []
        for gid in range(len(model.groups)):
            guard.check()
            self.groups.append(compile_group(model, self.local, gid, guard))
        self.thresholds = sorted({0} | {q for g in self.groups for q in g.envelope.q if q > 0})

    def solve(self, budget, guard):
        best = None
        best_t = 0
        visited = 0
        try:
            for t in self.thresholds:
                guard.check()
                value = self.model.base + self.local.free_score - budget*t
                for i, g in enumerate(self.groups):
                    if i % 256 == 0:
                        guard.check()
                    value += g.envelope.query(t)[0]
                visited += 1
                if best is None or value > best:
                    best, best_t = value, t
            status = 'optimal'
        except ResourceLimit:
            status = 'FEASIBLE_LIMIT' if best is not None else 'RESOURCE_LIMIT'
        x = None
        if best is not None:
            x = [0]*self.model.n
            write_free(self.local, x)
            for g in self.groups:
                _, index = g.envelope.query(best_t)
                g.recovery.write(index, self.local.components, x)
            # A threshold candidate is a lower bound; audit yields its full robust value.
            actual = audit(self.model, x, budget)
            if actual < best:
                raise ArithmeticError('scan threshold/witness mismatch')
            if status == 'optimal' and actual != best:
                raise ArithmeticError('scan omitted an optimal threshold')
            best = actual
        upper = best if status == 'optimal' else nominal_upper_bound(self.model)
        return dict(status=status, objective=best, x=x, lower_bound=best, upper_bound=upper,
                    absolute_gap=None if best is None else upper-best, proves_optimality=status=='optimal',
                    threshold=best_t, thresholds=len(self.thresholds), visited_thresholds=visited,
                    profile_states=sum(len(g.envelope.q) for g in self.groups), **self.local.stats)


def compressed_model(model, guard, *, local=None):
    if local is None:
        local = compile_locals(model, guard)
    b, sources, constraints, labels, mapping = [], [], [], [], []
    for gid, ids in enumerate(local.group_components):
        sources.append(dict(name=f'offset{gid}',scope=[],coeff=[],offset=model.offsets[gid]))
        labels.append(model.groups[gid])
        for cid in ids:
            opt = local.options[cid]
            scope = list(range(len(b),len(b)+len(opt.p)))
            b.extend(opt.p)
            sources.append(dict(name=f'local{cid}',scope=scope,coeff=list(opt.q),offset=0))
            labels.append(model.groups[gid])
            constraints.append(dict(name=f'choose{cid}',scope=scope,coeff=[1]*len(scope),lb=1,ub=1))
            mapping.extend((cid,j) for j in range(len(opt.p)))
    transformed = validate_and_freeze(dict(instance=dict(n=len(b),b=b,sources=sources,constraints=constraints,
        base_offset=model.base+local.free_score),spec=dict(source_groups=labels,budget=model.default_budget)))
    return transformed, local, mapping


class Native:
    def __init__(self, model, method):
        self.m, self.method = model, method
        self.base = model.base + sum(model.offsets)
        self.co = list(model.b)
        for row in model.rows:
            for v,w in row:
                self.co[v] += w
        self.maxq = [max(0,o+sum(max(0,w) for _,w in row)) for o,row in zip(model.offsets,model.rows)]
        M = max([0]+self.maxq)
        if method == 'scip':
            from pyscipopt import Model, quicksum
            self.quicksum = quicksum
            s = Model(); s.hideOutput()
            s.setIntParam('parallel/maxnthreads',1)
            s.setIntParam('randomization/randomseedshift',20261105)
            s.setRealParam('limits/gap',0.); s.setRealParam('limits/absgap',0.)
            self.x = [s.addVar(vtype='B',name=f'x{v}') for v in range(model.n)]
            self.t = s.addVar(lb=0,ub=M,name='t')
            self.z = [s.addVar(lb=0,ub=u,name=f'z{g}') for g,u in enumerate(self.maxq)]
            for c in model.constraints:
                e = quicksum(w*self.x[v] for v,w in zip(c.scope,c.coeff))
                if c.lb is not None and c.lb == c.ub:
                    s.addCons(e==c.lb)
                else:
                    if c.lb is not None: s.addCons(e>=c.lb)
                    if c.ub is not None: s.addCons(e<=c.ub)
            for g,row in enumerate(model.rows):
                s.addCons(self.z[g]+self.t >= model.offsets[g]+quicksum(w*self.x[v] for v,w in row))
        elif method == 'highs':
            import highspy
            import numpy as np
            s = highspy.Highs()
            for key,value in [('output_flag',False),('threads',1),('random_seed',20261105),('mip_rel_gap',0.),('mip_abs_gap',0.)]:
                s.setOptionValue(key,value)
            n = model.n; G = len(model.groups); N = n+1+G
            costs = np.array(self.co+[0]+[-1]*G,dtype=float)
            lower = np.zeros(N); upper = np.array([1]*n+[M]+self.maxq,dtype=float)
            s.addCols(N,costs,lower,upper,0,np.zeros(N+1,dtype=np.int32),np.empty(0,dtype=np.int32),np.empty(0))
            if n:
                s.changeColsIntegrality(n,np.arange(n,dtype=np.int32),np.ones(n,dtype=np.uint8))
            starts=[0]; indices=[]; values=[]; lbs=[]; ubs=[]
            for c in model.constraints:
                indices.extend(c.scope); values.extend(c.coeff); starts.append(len(indices))
                lbs.append(-highspy.kHighsInf if c.lb is None else c.lb)
                ubs.append(highspy.kHighsInf if c.ub is None else c.ub)
            for g,row in enumerate(model.rows):
                indices.extend(v for v,w in row); values.extend(-w for v,w in row)
                indices.extend([n,n+1+g]); values.extend([1,1]); starts.append(len(indices))
                lbs.append(model.offsets[g]); ubs.append(highspy.kHighsInf)
            s.addRows(len(lbs),np.array(lbs,dtype=float),np.array(ubs,dtype=float),len(indices),
                      np.array(starts,dtype=np.int32),np.array(indices,dtype=np.int32),np.array(values,dtype=float))
            s.setMaximize(); self.t = n; self.x = list(range(n))
        else:
            from ortools.sat.python import cp_model
            self.cp = cp_model; s = cp_model.CpModel()
            self.x = [s.new_bool_var(f'x{v}') for v in range(model.n)]
            self.t = s.new_int_var(0,M,'t')
            self.z = [s.new_int_var(0,u,f'z{g}') for g,u in enumerate(self.maxq)]
            for c in model.constraints:
                if c.lb == c.ub == 1 and c.coeff and all(w==1 for w in c.coeff):
                    s.add_exactly_one([self.x[v] for v in c.scope])
                else:
                    e = sum(w*self.x[v] for v,w in zip(c.scope,c.coeff))
                    if c.lb is not None and c.lb == c.ub: s.add(e==c.lb)
                    else:
                        if c.lb is not None: s.add(e>=c.lb)
                        if c.ub is not None: s.add(e<=c.ub)
            for g,row in enumerate(model.rows):
                s.add(self.z[g]+self.t >= model.offsets[g]+sum(w*self.x[v] for v,w in row))
        self.s = s

    def solve(self, budget, seconds, *, mip_start=None):
        if mip_start is not None:
            enter = perf_counter()
        s = self.s; m = self.m; x = None; raw = None; optimal = False
        upper = nominal_upper_bound(m); nodes = 0
        if self.method == 'scip':
            s.freeTransform()
            s.setObjective(self.quicksum(w*v for w,v in zip(self.co,self.x))-budget*self.t-self.quicksum(self.z)+self.base,'maximize')
            if mip_start is not None:
                mip_start()
                seconds -= perf_counter() - enter
            s.setRealParam('limits/time',max(.001,seconds)); s.optimize()
            native = str(s.getStatus()); optimal = native=='optimal'; nodes = s.getNNodes()
            if s.getNSols(): x = [int(round(s.getVal(v))) for v in self.x]; raw = s.getObjVal()
            ub = s.getDualbound()
            if math.isfinite(ub): upper = min(upper,math.ceil(ub+1e-6))
        elif self.method == 'highs':
            s.changeColCost(self.t,-budget); s.setOptionValue('time_limit',max(.001,seconds)); s.run()
            native = s.modelStatusToString(s.getModelStatus()); optimal = native=='Optimal'
            sol = s.getSolution(); info = s.getInfo(); nodes = info.mip_node_count
            if sol.value_valid: x = [int(round(sol.col_value[v])) for v in self.x]; raw = s.getObjectiveValue()+self.base
            ub = info.mip_dual_bound+self.base
            if math.isfinite(ub): upper = min(upper,math.ceil(ub+1e-6))
        else:
            s.maximize(sum(w*v for w,v in zip(self.co,self.x))-budget*self.t-sum(self.z)+self.base)
            solver = self.cp.CpSolver()
            solver.parameters.max_time_in_seconds = max(.001,seconds)
            solver.parameters.num_search_workers = 1; solver.parameters.random_seed = 20261105
            solver.parameters.relative_gap_limit = 0.; solver.parameters.absolute_gap_limit = 0.
            native = solver.status_name(solver.solve(s)); optimal = native=='OPTIMAL'; nodes = solver.num_branches
            if native in ('OPTIMAL','FEASIBLE'):
                x = [int(solver.value(v)) for v in self.x]; raw = solver.objective_value
                upper = min(upper,math.ceil(solver.best_objective_bound+1e-6))
        value = None if x is None else audit(m,x,budget)
        if optimal and (value is None or abs(raw-value)>1e-4):
            optimal = False; native = 'FEASIBLE_NUMERICAL'
        if optimal: upper = value
        if value is not None and upper < value: raise ArithmeticError('native bound below witness')
        infeasible = native.lower() in ('infeasible',)
        return dict(status='optimal' if optimal else ('infeasible' if infeasible else native),
                    objective=value,x=x,lower_bound=value,upper_bound=None if infeasible else upper,
                    absolute_gap=None if value is None else upper-value,proves_optimality=optimal or infeasible,
                    native_objective=raw,native_status=native,native_nodes=int(nodes),budget=budget)
