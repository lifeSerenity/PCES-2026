"""Certified meet-in-the-middle for recognized binary balance structure.

Standard subset-sum technique; not a generic cure for exponential complexity.
At most 2^18 stored half states. Other half is streamed in Gray-code order.
"""
from bisect import bisect_left


def gray_sums(weights):
    total=previous=0;yield 0,0
    for index in range(1,1<<len(weights)):
        mask=index^(index>>1);changed=mask^previous;bit=changed.bit_length()-1
        total+=weights[bit] if mask&changed else -weights[bit]
        yield total,mask;previous=mask


def balance_mitm(engine,budget,upper,update,stats):
    if budget!=1 or len(engine.model.groups)!=1 or engine.exact_groups:return False
    base=0;constant=engine.model.offsets[0];binary=[];choices=[]
    for i,opt in enumerate(engine.opts):
        if len(opt.p)>2 or any(2*p+q!=2*opt.p[0]+opt.q[0] for p,q in zip(opt.p,opt.q)):return False
        low=len(opt.p)-1;choices.append(low);base+=opt.p[low];constant+=2*opt.p[0]+opt.q[0]
        if len(opt.p)==2:binary.append((i,opt.p[0]-opt.p[1]))
    half=len(binary)//2;count=1<<half
    if count>262144 or engine.guard.live_base+4*count>engine.guard.limits.max_profile_states:return False
    engine.guard.check();engine.guard.states(4*count)
    stats.update(mitm_half_states=count,mitm_streamed_states=0,mitm_complete=False)
    left=binary[:half];right=binary[half:];entries=[]
    for number,(value,mask) in enumerate(gray_sums([w for i,w in left])):
        if number%256==0:engine.guard.check()
        entries.append((value,mask))
    entries.sort();values=[v for v,m in entries]
    best=None;best_choice=None
    offset=engine.model.base+engine.local.free_score
    for number,(rv,rm) in enumerate(gray_sums([w for i,w in right])):
        if number%256==0:engine.guard.check()
        stats['mitm_streamed_states']=number+1
        # Integer ceil avoids floating-point half targets for huge coefficients.
        target=(constant-2*(base+rv)+1)//2;pos=bisect_left(values,target)
        for j in (pos-1,pos):
            if not 0<=j<len(entries):continue
            lv,lm=entries[j];u=base+lv+rv;value=offset+min(u,constant-u)
            if best is None or value>best:
                current=list(choices)
                for bit,(i,w) in enumerate(left):
                    if lm>>bit&1:current[i]=0
                for bit,(i,w) in enumerate(right):
                    if rm>>bit&1:current[i]=0
                best=value;best_choice=tuple(current);update(best,best_choice)
                if best==upper:
                    stats['mitm_complete']=True;return True
    # Every right subset checked against its two closest left sums: exact optimum.
    stats['mitm_complete']=True
    return True
