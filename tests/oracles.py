"""Independent raw-row brute force and reproducible signed test generators."""
import itertools
import random


def raw_value(payload, x, budget=None):
    inst, spec = payload['instance'], payload['spec']
    gamma = spec['budget'] if budget is None else budget
    for c in inst['constraints']:
        value = sum(a*x[v] for v,a in zip(c['scope'], c['coeff']))
        if (c.get('lb') is not None and value < c['lb']) or (c.get('ub') is not None and value > c['ub']):
            return None
    groups = list(dict.fromkeys(spec['source_groups']))
    values = {g:0 for g in groups}
    for s,g in zip(inst['sources'], spec['source_groups']):
        values[g] += s.get('offset',0) + sum(a*x[v] for v,a in zip(s['scope'],s['coeff']))
    nominal = inst.get('base_offset',0) + sum(a*bit for a,bit in zip(inst['b'],x)) + sum(values.values())
    # Enumerate actual failure sets, independent of the solver's top-positive formula.
    return min(nominal-sum(values[g] for g in removed)
               for k in range(gamma+1) for removed in itertools.combinations(groups,k))


def brute_force(payload, budget=None):
    best = None; witness = None
    for x in itertools.product((0,1), repeat=payload['instance']['n']):
        value = raw_value(payload,x,budget)
        if value is not None and (best is None or value>best):
            best,witness=value,list(x)
    return best,witness


def random_separable(seed, max_n=9):
    r=random.Random(seed)
    n=r.randint(0,max_n); groups=r.randint(0,4)
    b=[r.randint(-9,9) for _ in range(n)]
    sources=[]; labels=[]; constraints=[]; parts=[]
    start=0
    while start<n:
        size=min(r.randint(1,3),n-start); vs=list(range(start,start+size)); start+=size
        parts.append(vs)
        target=r.randint(0,size)
        if r.random()<.5:
            constraints.append(dict(name=f'eq{len(constraints)}',scope=vs,coeff=[1]*size,lb=target,ub=target))
        else:
            a=[r.choice([-2,-1,1,2]) for _ in vs]
            witness=[r.randint(0,1) for _ in vs]; val=sum(x*y for x,y in zip(a,witness))
            constraints.append(dict(name=f'c{len(constraints)}',scope=vs,coeff=a,lb=val-r.randint(0,2),ub=val+r.randint(0,2)))
        if groups:
            gid=r.randrange(groups); w=[r.randint(-12,12) for _ in vs]
            split=[r.randint(-7,7) for _ in vs]
            for coeff in (split,[a-z for a,z in zip(w,split)]):
                sources.append(dict(name=f's{len(sources)}',scope=vs,coeff=coeff,offset=r.randint(-5,5)))
                labels.append(f'g{gid}')
    # Include every declared group, including source-only constant groups.
    for g in range(groups):
        sources.append(dict(name=f's{len(sources)}',scope=[],coeff=[],offset=r.randint(-8,8))); labels.append(f'g{g}')
    if n and groups and r.random()<.2:
        # Two opposite sources in another group cancel before support certification.
        v=r.randrange(n); gid=r.randrange(groups); coefficient=r.choice([-13,13])
        for a in (coefficient,-coefficient):
            sources.append(dict(name=f's{len(sources)}',scope=[v],coeff=[a],offset=0)); labels.append(f'g{gid}')
    if r.random()<.05:
        constraints.append(dict(name='constant_impossible',scope=[],coeff=[],lb=1,ub=None))
    return dict(instance=dict(n=n,b=b,sources=sources,constraints=constraints,gamma=0,
                              base_offset=r.randint(-9,9),name=f'random_{seed}'),
                spec=dict(source_groups=labels,budget=r.randint(0,groups)))


def tradeoff_case():
    # One group, three alternatives: (p,p+q)=(0,10),(4,4),(10,0).
    # Gamma=1. The unsupported middle Pareto point is uniquely optimal.
    return dict(instance=dict(n=3,b=[0,4,10],base_offset=0,gamma=0,
                             sources=[dict(name='s',scope=[0,1,2],coeff=[10,0,-10],offset=0)],
                             constraints=[dict(name='choose',scope=[0,1,2],coeff=[1,1,1],lb=1,ub=1)]),
                spec=dict(source_groups=['g'],budget=1))


def coupled_case(seed):
    r=random.Random(seed)
    n=6
    sources=[dict(name=f's{v}',scope=[v],coeff=[r.choice([-8,-3,2,7])],offset=r.randint(-2,2)) for v in range(n)]
    # Star coupling can be removed by fixing its center. Leaves remain independent.
    constraints=[dict(name=f'edge{v}',scope=[0,v],coeff=[1,1],lb=0,ub=1) for v in range(1,n)]
    return dict(instance=dict(n=n,b=[r.randint(-5,5) for _ in range(n)],sources=sources,
                             constraints=constraints,gamma=0,base_offset=r.randint(-3,3)),
                spec=dict(source_groups=[f'g{v%3}' for v in range(n)],budget=r.randint(0,3)))


def two_tradeoffs():
    data=tradeoff_case();inst=data['instance'];inst['n']=6;inst['b']*=2
    inst['sources'].append(dict(name='s2',scope=[3,4,5],coeff=[10,0,-10],offset=0))
    inst['constraints'].append(dict(name='choose2',scope=[3,4,5],coeff=[1,1,1],lb=1,ub=1))
    data['spec']['source_groups'].append('g')
    return data
