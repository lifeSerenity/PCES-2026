"""Check Pareto dominance, threshold responses and interval bounds by enumeration."""
import itertools as it
import json
import math
import random
from fractions import Fraction as F

WEIGHTS = (0, 2, 4, 6, 8)
D = 8

def sums(tables, offset):
    return [(sum(p for p, q in choice), offset + sum(q for p, q in choice))
            for choice in it.product(*tables)]

def direct_values(groups):
    """Enumerate actual allowed failure subsets, independently of a top sort."""
    g = len(groups)
    result = [None] * (g + 1)
    masks = [m for n in range(g + 1) for m in it.combinations(range(g), n)]
    for choice in it.product(*groups):
        nominal = sum(p + q for p, q in choice)
        for budget in range(g + 1):
            worst = min(nominal - sum(choice[i][1] for i in mask)
                        for mask in masks if len(mask) <= budget)
            result[budget] = worst if result[budget] is None else max(result[budget], worst)
    return result

def response(group, t):
    return max(p + min(q, t) for p, q in group)

def events(group, cap):
    """All possible segment crossings, including inactive ones."""
    result = {F(0), F(cap)}
    for p, q in group:
        if 0 <= q <= cap:
            result.add(F(q))
        for p2, q2 in group:
            cross = p + q - p2
            if 0 <= cross <= cap:
                result.add(F(cross))
    return result

def relaxed_bound(tables, offsets, allowed, exact, cap, budget):
    cuts = {F(0), F(cap)}
    coefficients = {}
    exact_states = {}
    for g, local in enumerate(tables):
        if g in exact:
            exact_states[g] = sums(local, offsets[g])
            cuts |= events(exact_states[g], cap)
            continue
        lines = []
        for k in WEIGHTS:
            intercept = k * offsets[g] + sum(
                max(D*p + k*q for p, q in opts) for opts in allowed[g])
            lines.append((intercept, D-k))
        coefficients[g] = lines
        for b1, m1 in lines:
            for b2, m2 in lines:
                if m1 != m2:
                    cross = F(b2-b1, m1-m2)
                    if 0 <= cross <= cap:
                        cuts.add(cross)
    def value(t):
        return (sum(response(s, t) for s in exact_states.values())
                + sum(min(F(b, D) + F(m, D)*t for b, m in ls)
                      for ls in coefficients.values()) - budget*t)
    best = max(map(value, cuts))
    return best.numerator // best.denominator

def main():
    if not __debug__:
        raise RuntimeError('Run this check with Python assertions enabled.')
    checks = dict(dominance_pairs=0, continuation_responses=0,
                  quadratic_families=0, quadratic_sums=0,
                  random_models=0, integer_budget_optima=0,
                  fractional_curve_points=0, node_bounds=0, singleton_closures=0)
    states = list(it.product(range(-2, 3), repeat=2))
    for (pa, qa), (pb, qb) in it.product(states, repeat=2):
        criterion = pa >= pb and pa+qa >= pb+qb
        values = [pa + min(qa+q, t) >= pb + min(qb+q, t)
                  for q in range(-5, 6) for t in range(6)]
        assert all(values) == criterion
        checks['dominance_pairs'] += 1
        checks['continuation_responses'] += len(values)
    for s in range(1, 21):
        first = [((s-1-i)*s, i*s-(s-1-i)*s) for i in range(s)]
        second = [(s-1-j, j-(s-1-j)) for j in range(s)]
        merged = sums([first, second], 0)
        pv = sorted((p, p+q) for p, q in merged)
        assert len(set(pv)) == s*s
        assert all(pv[i][0] < pv[i+1][0] and pv[i][1] > pv[i+1][1]
                   for i in range(len(pv)-1))
        exact = max(min(p, p+q) for p, q in merged)
        half = sum(max(F(p) + F(q, 2) for p, q in opts) for opts in (first, second))
        assert exact == (s*s-1)//2 == math.floor(half)
        u = (s*s-1)//2
        i, j = divmod(u, s)
        p = first[i][0] + second[j][0]
        q = first[i][1] + second[j][1]
        assert min(p, p+q) == exact
        checks['quadratic_families'] += 1
        checks['quadratic_sums'] += len(merged)
    rng = random.Random(20261105)
    for model in range(75):
        gcount = rng.randint(1, 3)
        tables = [[sorted([(rng.randint(-12, 12), rng.randint(-12, 12))
                           for _ in range(rng.randint(2, 3))], key=lambda x:x[1])
                   for _ in range(rng.randint(1, 2))] for g in range(gcount)]
        offsets = [rng.randint(-7, 7) for g in range(gcount)]
        groups = [sums(local, offsets[g]) for g, local in enumerate(tables)]
        cap = max(max(0, offsets[g] + sum(max(0, q) for opts in local for p, q in opts))
                  for g, local in enumerate(tables))
        cuts = set.union(*(events(s, cap) for s in groups))
        direct = direct_values(groups)
        protected = [max(p for p, q in s) for s in groups]
        nominal = [max(p+q for p, q in s) for s in groups]
        virtual = sorted([max(0, v-p) for p, v in zip(protected, nominal)], reverse=True)
        curve = []
        thresholds = []
        for twice_gamma in range(2*gcount+1):
            gamma = F(twice_gamma, 2)
            scores = {t:sum(response(s, t) for s in groups)-gamma*t for t in cuts}
            value = max(scores.values())
            threshold = min(t for t, v in scores.items() if v == value)
            curve.append(value)
            thresholds.append(threshold)
            if twice_gamma % 2 == 0:
                budget = twice_gamma//2
                assert value == direct[budget]
                assert sum(nominal)-sum(virtual[:budget]) >= value
                checks['integer_budget_optima'] += 1
            checks['fractional_curve_points'] += 1
        assert all(-F(cap, 2) <= b-a <= 0 for a, b in zip(curve, curve[1:]))
        assert all(curve[i+2]-curve[i+1] >= curve[i+1]-curve[i] for i in range(len(curve)-2))
        assert all(a >= b for a, b in zip(thresholds, thresholds[1:]))
        exact_groups = {0} if gcount > 1 and model % 2 == 0 else set()
        for variant in range(4):
            allowed = []
            for g, local in enumerate(tables):
                choice = []
                for opts in local:
                    if variant == 0 or g in exact_groups:
                        choice.append(opts)
                    elif variant == 3:
                        choice.append([rng.choice(opts)])
                    else:
                        lo = rng.randrange(len(opts))
                        hi = rng.randrange(lo+1, len(opts)+1)
                        choice.append(opts[lo:hi])
                allowed.append(choice)
            restricted = [sums(local, offsets[g]) for g, local in enumerate(allowed)]
            restricted_values = direct_values(restricted)
            for budget, optimum in enumerate(restricted_values):
                bound = relaxed_bound(tables, offsets, allowed, exact_groups, cap, budget)
                assert bound >= optimum
                checks['node_bounds'] += 1
                if variant == 3:
                    assert bound == optimum
                    checks['singleton_closures'] += 1
        checks['random_models'] += 1
    print(json.dumps(dict(passed=True, checks=checks), indent=2))


if __name__ == '__main__':
    main()
