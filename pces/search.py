"""Exact interval branch-and-bound without merged tables for difficult groups.

Scalarized rational bounds certify every prune. Easy groups keep exact envelopes.
Local profiles are required. Worst-case running time remains exponential.
"""
from bisect import bisect_right
from fractions import Fraction
from time import perf_counter
from .compiler import ResourceLimit,compile_group,profile_storage,write_free
from .model import audit,nominal_upper_bound


class RangeMax:
    def __init__(self,values,guard):
        self.size=1<<(len(values)-1).bit_length();guard.states(2*self.size)
        self.tree=[None]*(2*self.size)
        for i,v in enumerate(values):self.tree[self.size+i]=(v,-i)
        for i in range(self.size-1,0,-1):
            a,b=self.tree[2*i],self.tree[2*i+1]
            self.tree[i]=b if a is None else a if b is None else max(a,b)

    def query(self,lo,hi):
        lo+=self.size;hi+=self.size;answer=None
        while lo<hi:
            if lo&1:
                val=self.tree[lo];answer=val if answer is None else max(answer,val);lo+=1
            if hi&1:
                hi-=1;val=self.tree[hi];answer=val if answer is None else max(answer,val)
            lo//=2;hi//=2
        return answer[0],-answer[1]


def concave_upper(coefficients,denominator,budget,exact=(0,0,()),guard=None):
    """Maximize sum of lower affine envelopes plus exact-group events, t>=0.

    Each relaxed group is concave; exact group envelopes need not be. Hence all
    event intervals are scanned. All crossings, slopes and values are rational.
    """
    initial,slope,exact_events=exact;events=dict(exact_events)
    for coeff in coefficients:
        if guard:guard.check()
        hull=[];starts=[]
        for k,b in coeff:
            m=denominator-k;cross=None
            while hull:
                om,ob=hull[-1];cross=Fraction(b-ob,om-m)
                if len(hull)==1 or cross>starts[-1]:break
                hull.pop();starts.pop()
            hull.append((m,b));starts.append(cross if len(hull)>1 else None)
        at=0
        while at+1<len(hull) and starts[at+1]<=0:at+=1
        m,b=hull[at];initial+=b;slope+=m
        for j in range(at+1,len(hull)):
            t=starts[j];events[t]=events.get(t,0)+hull[j][0]-hull[j-1][0]
    if guard:guard.events(len(events))
    derivative=slope-denominator*budget
    value=Fraction(initial);last=Fraction(0);best=value;best_t=last
    for t,delta in sorted(events.items()):
        if guard:guard.check()
        value+=derivative*(t-last);last=t;derivative+=delta
        if value>best:best,best_t=value,t
    if derivative>0:raise ArithmeticError('upper envelope tail is unbounded')
    return best,best_t


def robust_value(base,protected,loads,budget):
    if budget == 0:
        # No withdrawal. A supporting threshold must saturate all positive loads.
        return base + protected + sum(loads), max(0, max(loads, default=0))
    positive=sorted((q for q in loads if q>0),reverse=True)
    t=positive[budget-1] if len(positive)>=budget else 0
    return base+protected+sum(loads)-sum(positive[:budget]),t


class LocalSearch:
    D=8
    weights=(0,2,4,6,8)

    def __init__(self,model,local,guard):
        self.model,self.local,self.guard=model,local,guard
        forecasts=[]
        for ids in local.group_components:
            product=1
            for cid in ids:product=min(1000000000,product*len(local.options[cid].q))
            forecasts.append(product)
        hybrid=any(p>4096 for p in forecasts)
        self.exact_groups={};exact_storage=0
        self.ids=[];self.groups=[];self.opts=[];self.exact_positions={}
        self.offsets=list(model.offsets);ev={};initial=slope=occurrences=0
        for gid,ids in enumerate(local.group_components):
            if hybrid and forecasts[gid]<=4096:
                guard.live_base=local.stats['local_states']+exact_storage
                group=compile_group(model,local,gid,guard,True)
                exact_storage+=profile_storage(group);self.exact_groups[gid]=group
                self.exact_positions[len(self.opts)]=group
                self.ids.append(None);self.groups.append(gid);self.opts.append(group.envelope)
                self.offsets[gid]=0
                val,derivative,events=group.envelope.events(guard.check)
                initial+=self.D*val;slope+=self.D*derivative;occurrences+=len(events)
                guard.events(occurrences)
                for t,delta in events:ev[t]=ev.get(t,0)+self.D*delta
            else:
                for cid in ids:
                    self.ids.append(cid);self.groups.append(gid);self.opts.append(local.options[cid])
        self.ids=tuple(self.ids);self.groups=tuple(self.groups);self.opts=tuple(self.opts)
        self.exact_events=(initial,slope,tuple(ev.items()))
        self.ranges=tuple((0,len(o.q)) for o in self.opts)
        self.trees=[];stored=local.stats['local_states']+exact_storage
        for i,opt in enumerate(self.opts):
            if i in self.exact_positions:self.trees.append(None);continue
            guard.check();row=[]
            for k in self.weights:
                guard.live_base=stored
                tree=RangeMax([self.D*p+k*q for p,q in zip(opt.p,opt.q)],guard)
                row.append(tree);stored+=len(tree.tree)
            self.trees.append(row)
        guard.live_base=stored;self.storage=stored;self.bound_calls=0;self.option_queries=0

    def bound(self,ranges,budget):
        self.guard.check();self.bound_calls+=1
        coeff=[[k*offset for k in self.weights] for offset in self.model.offsets]
        for i,((lo,hi),gid) in enumerate(zip(ranges,self.groups)):
            if i%256==0:self.guard.check()
            if i in self.exact_positions:continue
            for j,tree in enumerate(self.trees[i]):
                coeff[gid][j]+=tree.query(lo,hi)[0];self.option_queries+=1
        scaled,t=concave_upper([list(zip(self.weights,row)) for gid,row in enumerate(coeff)
                               if gid not in self.exact_groups],self.D,budget,self.exact_events,self.guard)
        upper=self.model.base+self.local.free_score+scaled.numerator//(scaled.denominator*self.D)
        weights=[min(range(len(self.weights)),key=lambda j:row[j]+(self.D-self.weights[j])*t) for row in coeff]
        choices=[self.exact_positions[i].envelope.query(t)[1] if i in self.exact_positions else
                 self.trees[i][weights[gid]].query(*ranges[i])[1] for i,gid in enumerate(self.groups)]
        return upper,t,choices

    def improve(self,ranges,choices,threshold,budget,passes=3):
        choices=list(choices);loads=list(self.offsets);p=0
        for opt,gid,j in zip(self.opts,self.groups,choices):loads[gid]+=opt.q[j];p+=opt.p[j]
        order=sorted(range(len(self.opts)),key=lambda i:self.opts[i].q[ranges[i][1]-1]-self.opts[i].q[ranges[i][0]],reverse=True)
        best,_=robust_value(self.model.base+self.local.free_score,p,loads,budget);best_choices=tuple(choices)
        for sweep in range(passes):
            self.guard.check();changed=False
            for i in order:
                opt=self.opts[i];lo,hi=ranges[i];gid=self.groups[i];old=choices[i]
                other=loads[gid]-opt.q[old];split=bisect_right(opt.q,threshold-other,lo,hi)
                candidates=[]
                if split>lo:candidates.append(split-1)
                if split<hi:candidates.append(split)
                j=max(candidates,key=lambda z:(opt.p[z]+min(other+opt.q[z],threshold),-z))
                if j!=old:
                    p+=opt.p[j]-opt.p[old];loads[gid]+=opt.q[j]-opt.q[old];choices[i]=j;changed=True
            value,threshold=robust_value(self.model.base+self.local.free_score,p,loads,budget)
            if value>best:best=value;best_choices=tuple(choices)
            if not changed:break
        return best,best_choices

    def recover(self,choices):
        x=[0]*self.model.n;write_free(self.local,x)
        for i,(cid,opt,j) in enumerate(zip(self.ids,self.opts,choices)):
            if i in self.exact_positions:
                self.exact_positions[i].recovery.write(j,self.local.components,x);continue
            mask=opt.masks[j]
            for pos,v in enumerate(self.local.components[cid].variables):x[v]=(mask>>pos)&1
        return x


def search_local(model,local,guard,budget,max_nodes=50000,mitm=True,engine=None):
    start=perf_counter();incumbent=None;witness=None
    root_upper=nominal_upper_bound(model);pending=[];inflight=None;visited=0
    reason=None;root_gap=None;peak_pending=0;mitm_stats={}
    def update(value,choices):
        nonlocal incumbent,witness
        if incumbent is None or value>incumbent:incumbent,witness=value,choices
    try:
        if engine is None:engine=LocalSearch(model,local,guard)
        engine.guard=guard;engine.bound_calls=0;engine.option_queries=0;guard.live_base=engine.storage
        upper,t,linear=engine.bound(engine.ranges,budget);root_upper=upper
        for seed in [linear,[lo for lo,hi in engine.ranges],[hi-1 for lo,hi in engine.ranges]]:
            value,choices=engine.improve(engine.ranges,seed,t,budget)
            if incumbent is None or value>incumbent:incumbent,witness=value,choices
        root_gap=upper-incumbent
        if root_gap<0:raise ArithmeticError('scalarized upper below feasible value')
        complete=False
        if root_gap and mitm:
            from .balance import balance_mitm
            complete=balance_mitm(engine,budget,upper,update,mitm_stats)
            if complete:upper=root_upper=incumbent
        if root_gap and not complete:pending=[(upper,engine.ranges)];peak_pending=1
        while pending:
            guard.check()
            if visited>=max_nodes:reason='search_node_limit';break
            inherited,ranges=pending.pop();inflight=inherited
            if inherited<=incumbent:inflight=None;continue
            visited+=1;ub,t,linear=engine.bound(ranges,budget)
            if ub>inherited:raise ArithmeticError('restriction increased upper bound')
            if ub<=incumbent:inflight=None;continue
            value,choices=engine.improve(ranges,linear,t,budget)
            if value>incumbent:incumbent,witness=value,choices
            if ub<=incumbent:inflight=None;continue
            candidates=[i for i,(lo,hi) in enumerate(ranges) if hi-lo>1 and i not in engine.exact_positions]
            if not candidates:raise ArithmeticError('singleton domains leave a gap')
            i=max(candidates,key=lambda i:engine.opts[i].q[ranges[i][1]-1]-engine.opts[i].q[ranges[i][0]])
            lo,hi=ranges[i];mid=(lo+hi)//2
            a=list(ranges);a[i]=(lo,mid);b=list(ranges);b[i]=(mid,hi)
            first,second=(a,b) if witness[i]<mid else (b,a)
            guard.states(2*len(ranges)*(len(pending)+2))
            pending.append((ub,tuple(second)));pending.append((ub,tuple(first)))
            peak_pending=max(peak_pending,len(pending));inflight=None
    except ResourceLimit as exc:reason=str(exc)
    if incumbent is None:
        return dict(status='RESOURCE_LIMIT',reason=reason,objective=None,x=None,lower_bound=None,
                    upper_bound=root_upper,absolute_gap=None,proves_optimality=False,search_nodes=visited,
                    root_gap=root_gap,merged_profile_states=0)
    remaining=[ub for ub,r in pending]
    if inflight is not None:remaining.append(inflight)
    if reason and not remaining:remaining.append(root_upper)
    upper=max([incumbent]+remaining);status='optimal' if upper==incumbent else 'FEASIBLE_LIMIT'
    x=engine.recover(witness)
    if audit(model,x,budget)!=incumbent:raise ArithmeticError('search witness failed original audit')
    return dict(status=status,reason=None if status=='optimal' else reason,objective=incumbent,x=x,
                lower_bound=incumbent,upper_bound=upper,absolute_gap=upper-incumbent,proves_optimality=status=='optimal',
                budget=budget,search_nodes=visited,root_gap=root_gap,peak_pending_nodes=peak_pending,
                bound_calls=engine.bound_calls,range_queries=engine.option_queries,
                merged_profile_states=sum(len(g.envelope.q) for g in engine.exact_groups.values()),
                exact_groups=len(engine.exact_groups),searched_groups=len(model.groups)-len(engine.exact_groups),
                audit_calls=1,search_seconds=perf_counter()-start,scalar_weights=list(engine.weights),scalar_denominator=engine.D,**mitm_stats)
