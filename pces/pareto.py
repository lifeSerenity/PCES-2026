"""Exact Pareto sums. No local convex-hull replacement is used.

Generic heap sweep keeps O(min(m,n)+k) pairs, with dominance jumps.
Worst-case time remains O(m*n*log(m+n)); it is not a subquadratic guarantee.
Equal-grid concave profiles admit an exact O(m+n) marginal merge.
"""
from bisect import bisect_right
from heapq import heapify, heappop, heappush


def merge_profiles(left, q, p, guard, extra_storage=0):
    # left entries: (q, p, recovery node). Both inputs are Pareto and q-sorted.
    m, n = len(left), len(q)
    possible = m*n
    checks = 0
    def tick():
        nonlocal checks
        checks += 1
        if checks > guard.limits.max_merge_candidates:
            from .compiler import ResourceLimit
            raise ResourceLimit('merge_candidate_gate')
        if checks % 256 == 0:
            guard.check()
    def memory(k, heap=0):
        guard.states(extra_storage + len(left) + k + heap)
    def concave_step(loads, scores):
        if len(loads) < 2:
            return None
        step = loads[1]-loads[0]
        previous = None
        for i in range(1,len(loads)):
            if i % 256 == 0:
                guard.check()
            diff = scores[i]-scores[i-1]
            if loads[i]-loads[i-1] != step or (previous is not None and diff > previous):
                return None
            previous = diff
        return step
    qa = [r[0] for r in left]; pa = [r[1] for r in left]
    step_a, step_b = concave_step(qa,pa), concave_step(q,p)
    if m == 1 or n == 1 or (step_a is not None and step_a == step_b):
        # Greedy merge of two nonincreasing marginal sequences is exact.
        i = j = 0; out=[]
        while True:
            tick(); memory(len(out)+1)
            out.append((qa[i]+q[j],(pa[i]+p[j],left[i][2],j)))
            if i == m-1 and j == n-1:
                break
            # On ties increment right first, preserving the smallest left index.
            if j == n-1 or (i < m-1 and pa[i+1]-pa[i] > p[j+1]-p[j]):
                i += 1
            else:
                j += 1
        return out,dict(algorithm='concave_grid' if m>1 and n>1 else 'translation',
                        evaluated=checks,possible=possible,skipped=possible-checks)
    # p decreases and v=p+q increases along a Pareto q-sorted profile.
    # Use fewer heap rows. Retain the original recovery indices after swapping.
    a=[(pa[i],pa[i]+qa[i],i) for i in range(m)]
    b=[(p[j],p[j]+q[j],j) for j in range(n)]
    swapped=m>n
    if swapped:
        a,b=b,a
    vb=[r[1] for r in b]
    heap=[(-(u+b[0][0]),-(v+b[0][1]),i,0) for i,(u,v,_) in enumerate(a)]
    heapify(heap); memory(0,len(heap))
    best=None; out=[]
    while heap:
        negu,negv,i,j=heappop(heap); tick()
        u,v=-negu,-negv
        if best is None or v>best:
            left_index, right_index = a[i][2], b[j][2]
            if swapped:
                left_index, right_index = right_index, left_index
            out.append((v-u,(u,left[left_index][2],right_index)))
            best=v
        # All skipped pairs have p <= the point already scanned and v <= best.
        nxt=max(j+1,bisect_right(vb,best-a[i][1]))
        if nxt<len(b):
            heappush(heap,(-(a[i][0]+b[nxt][0]),-(a[i][1]+b[nxt][1]),i,nxt))
        memory(len(out),len(heap))
    return sorted(out),dict(algorithm='heap_skyline',evaluated=checks,possible=possible,
                            skipped=possible-checks)
