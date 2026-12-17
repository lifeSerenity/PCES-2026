"""Continuation-safe Pareto compilation with recoverable compact witnesses."""
from __future__ import annotations

from array import array
from collections import OrderedDict
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from .envelope import Envelope


class ResourceLimit(Exception):
    pass


class Unsupported(Exception):
    pass


class Infeasible(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Limits:
    time_limit: float | None = 60.0
    max_component_states: int = 1_000_000
    max_profile_states: int = 2_000_000
    max_merge_candidates: int = 2_000_000
    max_events: int = 2_000_000
    max_component_nodes: int = 2_000_000

    def __post_init__(self):
        if self.time_limit is not None and (isinstance(self.time_limit, bool) or
                not isinstance(self.time_limit, (int, float)) or not isfinite(self.time_limit) or self.time_limit < 0):
            raise ValueError('invalid time_limit')
        for name in ('max_component_states', 'max_profile_states', 'max_merge_candidates', 'max_events',
                     'max_component_nodes'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'invalid {name}')


class Guard:
    def __init__(self, limits, started=None, deadline=None):
        self.limits = limits
        started = perf_counter() if started is None else started
        self.deadline = (None if limits.time_limit is None else started + limits.time_limit) if deadline is None else deadline
        self.live_base = 0
        self.peak_items = 0

    def check(self):
        if self.deadline is not None and perf_counter() >= self.deadline:
            raise ResourceLimit('time_limit')

    def states(self, count):
        count += self.live_base
        self.peak_items = max(self.peak_items, count)
        if count > self.limits.max_profile_states:
            raise ResourceLimit('profile_storage_gate')

    def events(self, count):
        if count > self.limits.max_events:
            raise ResourceLimit('event_storage_gate')


@dataclass(frozen=True, slots=True)
class Component:
    variables: tuple
    constraints: tuple
    group: int | None


def effective_constraints(model):
    """Remove interval-proven tautologies; detect interval-proven infeasibility.

    These bounds use only x in {0,1}; no feasible assignment is removed.
    Fixed-point propagation is deliberately not part of this preprocessing.
    """
    kept=[]
    for c in model.constraints:
        lo=hi=0
        for a in c.coeff:
            if a>0:hi+=a
            else:lo+=a
        if (c.lb is not None and c.lb > hi) or (c.ub is not None and c.ub < lo):
            raise Infeasible('constraint_interval_infeasible:'+c.name)
        if ((c.lb is None or c.lb <= lo) and (c.ub is None or c.ub >= hi)):
            continue
        kept.append(c)
    return tuple(kept)


def components(model, excluded=frozenset(), require_support=True):
    """Use effective nonzero constraint scopes, after signed group cancellation."""
    effective = effective_constraints(model)
    parent = list(range(model.n))
    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]; v = parent[v]
        return v
    for c in effective:
        scope = [v for v, a in zip(c.scope, c.coeff) if a and v not in excluded]
        if scope:
            root = find(scope[0])
            for v in scope[1:]:
                other = find(v)
                if root != other:
                    parent[other] = root
        elif not excluded and ((c.lb is not None and c.lb > 0) or (c.ub is not None and c.ub < 0)):
            raise Infeasible('constant_constraint')
    variables, constraints, owners = {}, {}, {}
    for v in range(model.n):
        if v not in excluded:
            variables.setdefault(find(v), []).append(v)
    for c in effective:
        active = next((v for v, a in zip(c.scope, c.coeff) if a and v not in excluded), None)
        if active is not None:
            constraints.setdefault(find(active), []).append(c)
    for gid, row in enumerate(model.rows):
        for v, a in row:
            if v not in excluded:
                owners.setdefault(find(v), set()).add(gid)
    bad = [(tuple(vs), frozenset(owners[root])) for root, vs in variables.items() if len(owners.get(root, ())) > 1]
    if require_support and bad:
        raise Unsupported('constraint_component_couples_multiple_groups')
    result = tuple(Component(tuple(vs), tuple(constraints.get(root, ())),
                             next(iter(owners[root])) if len(owners.get(root, ())) == 1 else None)
                   for root, vs in variables.items())
    return result, bad


def prune_entries(entries, enabled=True):
    """Entries are q -> (p, payload...). Preserve a deterministic representative."""
    if not enabled:
        return sorted(entries.items())
    ordered = sorted(entries.items(), key=lambda item: (-item[1][0], -(item[1][0] + item[0]), item[0]))
    keep, best = [], None
    for q, value in ordered:
        second = value[0] + q
        if best is None or second > best:
            keep.append((q, value)); best = second
    return sorted(keep)


@dataclass(frozen=True, slots=True)
class Options:
    q: tuple
    p: tuple
    masks: tuple
    raw_states: int
    candidates: int | None
    onehot: bool
    binary_candidates: int | None = 0
    reduced_candidates: int = 0
    enumeration_nodes: int = 0
    pruned_nodes: int = 0
    feasible_leaves: int = 0
    exact_one_blocks: int = 0


def _binary_space(k):
    """Omit oversized theoretical counters; actual enumeration is unchanged.

    A large exactly-one row may be easy even when 2**k cannot safely be emitted
    as a JSON integer under Python's default conversion limit. None denotes an
    unavailable complete count, never a truncated count or an algorithm limit.
    """
    return (1 << k) if k <= 4096 else None


def _block_options(b, w, constraints, guard, prune):
    """Enumerate a disjoint exact-one cover and prune infeasible prefixes.

    Every omitted exact-one row is still a residual constraint. Min/max suffix
    sums use all choices of every remaining block, including signed coefficients.
    Thus a rejected prefix cannot have a feasible binary completion.
    Return None when there is no exact-one row to exploit.
    """
    k = len(b)
    eligible = [(tuple(i for i, _ in pairs), rid)
                for rid, (pairs, lb, ub) in enumerate(constraints)
                if pairs and lb == ub == 1 and all(a == 1 for _, a in pairs)]
    eligible.sort(key=lambda item: (-len(item[0]), item[0], item[1]))
    used, selected, blocks = set(), set(), []
    for positions, rid in eligible:
        if used.isdisjoint(positions):
            used.update(positions); selected.add(rid)
            blocks.append(tuple(1 << i for i in positions))
    if not blocks:
        return None
    exact_one_blocks = len(blocks)
    blocks.extend((0, 1 << i) for i in range(k) if i not in used)
    blocks.sort(key=lambda choices: min(mask.bit_length() for mask in choices if mask))
    candidates = 1
    for block in blocks:
        candidates *= len(block)
        if candidates > guard.limits.max_component_states:
            raise ResourceLimit('component_state_gate')
    residual = [row for rid, row in enumerate(constraints) if rid not in selected]
    count, rows = len(blocks), len(residual)
    # Reject excessive preprocessing before allocating choices and suffix grids.
    workspace = sum(len(block) * (3 + rows) for block in blocks)
    workspace += 2 * (count + 1) * rows + (count + 1) * (6 + rows)
    workspace += sum(len(pairs) for pairs, _, _ in residual) + 2 * rows
    guard.states(workspace)
    coefficients = [dict(pairs) for pairs, _, _ in residual]
    bounds = [(lb, ub) for _, lb, ub in residual]
    choices = []
    for block in blocks:
        guard.check()
        current = []
        for index, mask in enumerate(block):
            if index % 256 == 0:
                guard.check()
            pos = mask.bit_length() - 1
            current.append((mask, b[pos] if mask else 0, w[pos] if mask else 0,
                            tuple(row.get(pos, 0) if mask else 0 for row in coefficients)))
        choices.append(tuple(current))
    suffix_lo = [[0] * rows for _ in range(count + 1)]
    suffix_hi = [[0] * rows for _ in range(count + 1)]
    for depth in range(count - 1, -1, -1):
        guard.check()
        for rid in range(rows):
            if rid % 256 == 0:
                guard.check()
            values = [choice[3][rid] for choice in choices[depth]]
            suffix_lo[depth][rid] = suffix_lo[depth+1][rid] + min(values)
            suffix_hi[depth][rid] = suffix_hi[depth+1][rid] + max(values)
    # Include precomputed choices, suffix bounds and the maximum DFS stack in
    # logical storage accounting. The stack has one frame per block, not one
    # entry per binary assignment.

    def feasible(depth, sums):
        for rid, (lb, ub) in enumerate(bounds):
            if ((lb is not None and sums[rid] + suffix_hi[depth][rid] < lb) or
                    (ub is not None and sums[rid] + suffix_lo[depth][rid] > ub)):
                return False
        return True

    best = {}
    nodes, rejected, leaves = 1, 0, 0
    zeros = (0,) * rows
    if not feasible(0, zeros):
        raise Infeasible('empty_component_profile')
    # Frames hold depth, next choice, protected score, load, original mask, sums.
    stack = [[0, 0, 0, 0, 0, zeros]]
    while stack:
        frame = stack[-1]
        depth, index = frame[0], frame[1]
        if index == len(choices[depth]):
            stack.pop(); continue
        frame[1] += 1
        mask, p, q, values = choices[depth][index]
        nodes += 1
        if nodes > guard.limits.max_component_nodes:
            raise ResourceLimit('component_node_gate')
        if nodes % 256 == 0:
            guard.check()
        p += frame[2]; q += frame[3]; mask |= frame[4]
        sums = tuple(a + z for a, z in zip(frame[5], values))
        next_depth = depth + 1
        if not feasible(next_depth, sums):
            rejected += 1; continue
        if next_depth == count:
            leaves += 1
            old = best.get(q)
            if old is None or p > old[0] or (p == old[0] and mask < old[1]):
                best[q] = (p, mask)
                guard.states(workspace + len(best))
        else:
            stack.append([next_depth, 0, p, q, mask, sums])
    guard.check()
    if not best:
        raise Infeasible('empty_component_profile')
    kept = prune_entries(best, prune)
    binary_candidates = _binary_space(k)
    return Options(tuple(q for q, _ in kept), tuple(v[0] for _, v in kept),
                   tuple(v[1] for _, v in kept), len(best), binary_candidates, False,
                   binary_candidates, candidates, nodes, rejected, leaves, exact_one_blocks)


class LocalCache:
    """Bounded cache of completed local profiles, for conditioning reuse."""
    def __init__(self, max_states=100_000):
        if type(max_states) is not int or max_states < 1:
            raise ValueError('invalid cache state limit')
        self.max_states, self.size, self.hits = max_states, 0, 0
        self.data = OrderedDict()

    def get(self, key):
        value = self.data.get(key)
        if value is not None:
            self.data.move_to_end(key); self.hits += 1
        return value

    def put(self, key, value):
        size = len(value.q)
        if size > self.max_states:
            return
        while self.data and self.size + size > self.max_states:
            _, old = self.data.popitem(last=False); self.size -= len(old.q)
        self.data[key] = value; self.size += size


def local_options(model, component, row, guard, prune=True, fast=True, cache=None):
    variables = component.variables
    if fast and cache is None and len(component.constraints)==1:
        c=component.constraints[0]
        if c.lb==c.ub==1 and len(c.scope)==len(variables) and all(a==1 for a in c.coeff):
            count=len(variables)
            if count>guard.limits.max_component_states:raise ResourceLimit('component_state_gate')
            best={}
            for i,v in enumerate(variables):
                if i%256==0:guard.check()
                q,p=row.get(v,0),model.b[v];old=best.get(q)
                if old is None or p>old[0]:best[q]=(p,1<<i)
            guard.states(len(best));kept=prune_entries(best,prune)
            return Options(tuple(q for q,v in kept),tuple(v[0] for q,v in kept),
                           tuple(v[1] for q,v in kept),len(best),count,True,
                           _binary_space(count), count, feasible_leaves=count)
    index = {v: i for i, v in enumerate(variables)}
    local_constraints = tuple((tuple((index[v], a) for v, a in zip(c.scope, c.coeff) if a), c.lb, c.ub)
                              for c in component.constraints)
    b = tuple(model.b[v] for v in variables)
    w = tuple(row.get(v, 0) for v in variables)
    onehot = fast and any(lb == ub == 1 and len(pairs) == len(variables) and all(a == 1 for i, a in pairs)
                         for pairs, lb, ub in local_constraints)
    k = len(variables)
    key = (b, w, local_constraints, bool(prune), bool(fast)) if cache is not None else None
    if cache is not None:
        found = cache.get(key)
        if found is not None:
            return found
    if fast and not onehot:
        result = _block_options(b, w, local_constraints, guard, prune)
        if result is not None:
            if cache is not None:
                cache.put(key, result)
            return result
    if onehot:
        candidates = k
    else:
        if k >= guard.limits.max_component_states.bit_length():
            raise ResourceLimit('component_state_gate')
        candidates = 1 << k
    if candidates > guard.limits.max_component_states:
        raise ResourceLimit('component_state_gate')
    best = {}
    rows = [(dict(pairs), lb, ub) for pairs, lb, ub in local_constraints] if onehot else ()
    feasible_count = 0
    for i in range(candidates):
        if i % 256 == 0:
            guard.check()
        mask = (1 << i) if onehot else i
        if onehot:
            if any((lb is not None and r.get(i, 0) < lb) or (ub is not None and r.get(i, 0) > ub)
                   for r, lb, ub in rows):
                continue
            p, q = b[i], w[i]
        else:
            valid = True
            for pairs, lb, ub in local_constraints:
                value = sum(a for pos, a in pairs if mask >> pos & 1)
                if (lb is not None and value < lb) or (ub is not None and value > ub):
                    valid = False; break
            if not valid:
                continue
            p = sum(a for pos, a in enumerate(b) if mask >> pos & 1)
            q = sum(a for pos, a in enumerate(w) if mask >> pos & 1)
        feasible_count += 1
        previous = best.get(q)
        if previous is None or p > previous[0]:
            best[q] = (p, mask)
            guard.states(len(best))
    if not best:
        raise Infeasible('empty_component_profile')
    kept = prune_entries(best, prune)
    result = Options(tuple(q for q, v in kept), tuple(v[0] for q, v in kept),
                     tuple(v[1] for q, v in kept), len(best), candidates, onehot,
                     _binary_space(k), candidates, feasible_leaves=feasible_count)
    if cache is not None:
        cache.put(key, result)
    return result


@dataclass(frozen=True, slots=True)
class LocalCompilation:
    components: tuple
    options: tuple
    group_components: tuple
    free: tuple
    free_score: int
    stats: dict


def compile_locals(model, guard, prune=True, fast=True, cache=None):
    comps, _ = components(model)
    rows = [dict(row) for row in model.rows]
    options, free, grouping = [], [], [[] for _ in model.groups]
    free_score = raw = retained = candidates = onehot = 0
    binary_space = reduced = nodes = pruned = feasible = blocks = block_components = 0
    hits = cache.hits if cache else 0
    for cid, component in enumerate(comps):
        guard.check(); guard.live_base = retained
        before_hits = cache.hits if cache is not None else 0
        opt = local_options(model, component, rows[component.group] if component.group is not None else {},
                            guard, prune, fast, cache)
        options.append(opt)
        raw += opt.raw_states; retained += len(opt.q); onehot += opt.onehot
        candidates = (None if candidates is None or opt.candidates is None
                      else candidates + opt.candidates)
        possible = opt.binary_candidates
        if possible == 0:  # Compatible with older cached Options constructors.
            possible = _binary_space(len(component.variables))
        binary_space = None if binary_space is None or possible is None else binary_space + possible
        reduced += opt.reduced_candidates or opt.candidates
        if cache is None or cache.hits == before_hits:
            nodes += opt.enumeration_nodes; pruned += opt.pruned_nodes; feasible += opt.feasible_leaves
        blocks += opt.exact_one_blocks; block_components += bool(opt.exact_one_blocks)
        if component.group is None:
            chosen = max(range(len(opt.p)), key=lambda i: (opt.p[i], -opt.masks[i]))
            free_score += opt.p[chosen]; free.append((cid, opt.masks[chosen]))
        else:
            grouping[component.group].append(cid)
    guard.live_base = 0; guard.states(retained)
    return LocalCompilation(comps, tuple(options), tuple(tuple(ids) for ids in grouping), tuple(free), free_score,
                            dict(component_count=len(comps), local_states_raw=raw, local_states=retained,
                                 candidate_assignments=candidates, exactly_one_components=onehot,
                                 binary_assignment_space=binary_space, reduced_candidate_assignments=reduced,
                                 local_enumeration_nodes=nodes, local_pruned_nodes=pruned,
                                 local_feasible_leaves=feasible, exactly_one_blocks=blocks,
                                 block_compiled_components=block_components,
                                 local_cache_hits=(cache.hits - hits) if cache else 0,
                                 redundant_constraints_removed=len(model.constraints)-sum(len(c.constraints) for c in comps)))


@dataclass(frozen=True, slots=True)
class Recovery:
    left_bytes: bytes
    right_bytes: bytes
    masks: tuple
    roots: tuple
    fixed: tuple = ()

    @property
    def size(self):
        return len(self.fixed) + len(self.left_bytes) // array('q').itemsize

    def write(self, index, components, x):
        for cid, mask in self.fixed:
            for pos, v in enumerate(components[cid].variables):
                x[v] = (mask >> pos) & 1
        left, right = memoryview(self.left_bytes).cast('q'), memoryview(self.right_bytes).cast('q')
        stack = [self.roots[index]] if self.roots[index] >= 0 else []
        while stack:
            node = stack.pop()
            if left[node] < 0:
                cid, mask = -left[node] - 1, self.masks[right[node]]
                for pos, v in enumerate(components[cid].variables):
                    x[v] = (mask >> pos) & 1
            else:
                stack.append(right[node]); stack.append(left[node])


class Arena:
    def __init__(self, guard):
        self.left, self.right, self.masks = array('q'), array('q'), []
        self.guard = guard

    def leaf(self, cid, mask):
        self.guard.states(2 * (len(self.left) + 1) + len(self.masks) + 1)
        node = len(self.left)
        self.left.append(-cid - 1); self.right.append(len(self.masks)); self.masks.append(mask)
        return node

    def join(self, a, b):
        if a < 0:
            return b
        self.guard.states(2 * (len(self.left) + 1) + len(self.masks))
        node = len(self.left); self.left.append(a); self.right.append(b)
        return node

    def freeze(self, roots, fixed=()):
        live, stack = set(), [r for r in roots if r >= 0]
        while stack:
            node = stack.pop()
            if node in live:
                continue
            live.add(node)
            if self.left[node] >= 0:
                stack.extend((self.left[node], self.right[node]))
        remap = {old: new for new, old in enumerate(sorted(live))}
        left, right, masks = array('q'), array('q'), []
        for old in sorted(live):
            a, b = self.left[old], self.right[old]
            if a < 0:
                left.append(a); right.append(len(masks)); masks.append(self.masks[b])
            else:
                left.append(remap[a]); right.append(remap[b])
        return Recovery(left.tobytes(), right.tobytes(), tuple(masks),
                        tuple(remap[r] if r >= 0 else -1 for r in roots), tuple(fixed))


@dataclass(frozen=True, slots=True)
class DirectRecovery:
    """Fixed components plus at most one variable component; no merge DAG needed."""
    fixed: tuple
    choice_component: int | None
    masks: tuple

    @property
    def size(self):
        return len(self.fixed) + len(self.masks)

    def write(self, index, components, x):
        for cid, mask in self.fixed:
            for pos, v in enumerate(components[cid].variables):
                x[v] = (mask >> pos) & 1
        if self.choice_component is not None:
            mask = self.masks[index]
            for pos, v in enumerate(components[self.choice_component].variables):
                x[v] = (mask >> pos) & 1


@dataclass(frozen=True, slots=True)
class GroupProfile:
    envelope: Envelope
    recovery: Recovery | DirectRecovery
    pair_candidates: int
    nodes_allocated: int
    merge_statistics: tuple = ()


def compile_group(model, locals_, gid, guard, prune=True):
    fixed, active, fixed_q, fixed_p = [], [], 0, 0
    for cid in locals_.group_components[gid]:
        opt = locals_.options[cid]
        if len(opt.q) == 1:
            fixed.append((cid, opt.masks[0])); fixed_q += opt.q[0]; fixed_p += opt.p[0]
        else:
            active.append(cid)
    # Fixed decisions remain removable group loads; their q is NOT moved to beta.
    if len(active) <= 1:
        if active:
            cid = active[0]; opt = locals_.options[cid]
            q = tuple(model.offsets[gid] + fixed_q + a for a in opt.q)
            p = tuple(fixed_p + a for a in opt.p)
            recovery = DirectRecovery(tuple(fixed), cid, opt.masks)
        else:
            q, p = (model.offsets[gid] + fixed_q,), (fixed_p,)
            recovery = DirectRecovery(tuple(fixed), None, ())
        guard.states(6 * len(q) + 2 * recovery.size + len(recovery.masks))
        return GroupProfile(Envelope.build(q, p), recovery, 0, recovery.size)
    arena = Arena(guard)
    current = [(fixed_q, fixed_p, -1)]
    pairs = 0
    merge_stats = []
    for cid in active:
        guard.check()
        opt = locals_.options[cid]
        count = len(current) * len(opt.q)
        if prune and count > 256:
            from .pareto import merge_profiles
            kept, detail = merge_profiles(current, opt.q, opt.p, guard,
                                           2*len(arena.left)+len(arena.masks))
            pairs += detail['evaluated']; merge_stats.append(detail)
        else:
            if count > guard.limits.max_merge_candidates:
                raise ResourceLimit('merge_candidate_gate')
            pairs += count
            winners = {}
            step = 0
            for q1, p1, node1 in current:
                for j, (q2, p2) in enumerate(zip(opt.q, opt.p)):
                    step += 1
                    if step % 256 == 0:
                        guard.check()
                    q, p = q1 + q2, p1 + p2
                    old = winners.get(q)
                    if old is None or p > old[0]:
                        winners[q] = (p, node1, j)
                        guard.states(len(winners) + 2 * len(arena.left) + len(arena.masks))
            kept = prune_entries(winners, prune)
            merge_stats.append(dict(algorithm='cartesian',evaluated=count,possible=count,skipped=0))
        leaf_ids, current = {}, []
        for q, (p, previous, j) in kept:
            if j not in leaf_ids:
                leaf_ids[j] = arena.leaf(cid, opt.masks[j])
            current.append((q, p, arena.join(previous, leaf_ids[j])))
    recovery = arena.freeze(tuple(node for q, p, node in current), fixed)
    q = tuple(q + model.offsets[gid] for q, p, node in current)
    p = tuple(p for q, p, node in current)
    guard.states(6 * len(q) + 2 * recovery.size + len(recovery.masks))
    return GroupProfile(Envelope.build(q, p), recovery, pairs, len(arena.left), tuple(merge_stats))


def write_free(locals_, x):
    for cid, mask in locals_.free:
        for pos, v in enumerate(locals_.components[cid].variables):
            x[v] = (mask >> pos) & 1


def profile_storage(group):
    return 6 * len(group.envelope.q) + 2 * group.recovery.size + len(group.recovery.masks)
