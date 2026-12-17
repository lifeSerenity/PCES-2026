"""Deterministic nontrivial regression and benchmark families."""
import random


def frontiers_case(frontiers,name='frontiers'):
    b=[];sources=[];constraints=[]
    for cid,points in enumerate(frontiers):
        scope=list(range(len(b),len(b)+len(points)))
        b.extend(p for p,v in points)
        sources.append(dict(name=f's{cid}',scope=scope,coeff=[v-p for p,v in points],offset=0))
        constraints.append(dict(name=f'choose{cid}',scope=scope,coeff=[1]*len(scope),lb=1,ub=1))
    return dict(instance=dict(name=name,n=len(b),b=b,sources=sources,constraints=constraints,
                              base_offset=0,gamma=0),spec=dict(source_groups=['g']*len(sources),budget=1))


def regular_merge(size=1500):
    points=[(i,size-1-i) for i in range(size)]
    return frontiers_case([points,points],f'regular_{size}')


def irregular_merge(size=400,seed=20261104):
    r=random.Random(seed);frontiers=[]
    for _ in range(2):
        p=10*size;v=0;points=[]
        for i in range(size):
            p-=r.randint(1,20);v+=r.randint(1,20);points.append((p,v))
        frontiers.append(points)
    return frontiers_case(frontiers,f'irregular_{size}_{seed}')


def quadratic_output(size=100):
    return frontiers_case([[((size-1-i)*size,i*size) for i in range(size)],
                           [(size-1-j,j) for j in range(size)]],f'quadratic_output_{size}')


def repeated_tradeoff(groups=512):
    b=[];sources=[];constraints=[]
    for gid in range(groups):
        scope=list(range(len(b),len(b)+3));b.extend([0,4,10])
        sources.append(dict(name=f's{gid}',scope=scope,coeff=[10,0,-10],offset=0))
        constraints.append(dict(name=f'choose{gid}',scope=scope,coeff=[1]*3,lb=1,ub=1))
    return dict(instance=dict(name=f'tradeoff_{groups}',n=len(b),b=b,sources=sources,constraints=constraints,
                              base_offset=0,gamma=0),spec=dict(source_groups=[f'g{i}' for i in range(groups)],budget=groups))


def redundant_constraint(n=21):
    return dict(instance=dict(name=f'redundant_{n}',n=n,b=[1]*n,base_offset=0,gamma=0,
                             sources=[dict(name='s',scope=list(range(n)),coeff=[1]*n,offset=0)],
                             constraints=[dict(name='tautology',scope=list(range(n)),coeff=[1]*n,ub=n,lb=None)]),
                spec=dict(source_groups=['g'],budget=1))


def source_free_hub(leaves=200):
    sources=[dict(name=f's{v}',scope=[v],coeff=[1],offset=0) for v in range(leaves)]
    constraints=[dict(name=f'edge{v}',scope=[leaves,v],coeff=[1,1],lb=None,ub=1) for v in range(leaves)]
    return dict(instance=dict(name=f'hub_{leaves}',n=leaves+1,b=[1]*(leaves+1),base_offset=0,gamma=0,
                             sources=sources,constraints=constraints),
                spec=dict(source_groups=[f'g{v%2}' for v in range(leaves)],budget=1))


def inconsistent_rows(seed):
    # Each row separately has a feasible binary assignment; jointly inconsistent.
    r=random.Random(seed);n=r.randint(2,9);w=r.randint(1,9)
    return dict(instance=dict(name=f'inconsistent_{seed}',n=n,b=[r.randint(-5,5) for _ in range(n)],
                             base_offset=0,gamma=0,
                             sources=[dict(name='s',scope=list(range(n)),coeff=[r.randint(-9,9) for _ in range(n)],offset=-3)],
                             constraints=[dict(name='one',scope=[0,1],coeff=[w,w],lb=w,ub=w),
                                          dict(name='equal',scope=[0,1],coeff=[w,-w],lb=0,ub=0)]),
                spec=dict(source_groups=['g'],budget=r.randint(0,1)))
