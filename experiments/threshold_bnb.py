"""Büsing et al.'s threshold BnB, specialized to one-hot cliques.

The implementation uses SCIP for the interval LPs and MILPs. It retains
the clique relaxation, interval optimality cuts, best-bound threshold
branching, and LP-to-MILP switch. Singleton intervals use the exact
one-hot nominal optimizer. It is an independent implementation.
"""

from bisect import bisect_right
from heapq import heappop, heappush
from math import inf, isfinite
from time import perf_counter

import numpy as np
from pyscipopt import SCIP_PARAMSETTING, quicksum

from pces.compiler import write_free
from pces.model import audit
from experiments.scenario import scip_model


DUAL_SCALE = 1 << 24


class ThresholdBnB:
    def __init__(self, model, local, groups):
        self.original = model
        self.local = local
        self.groups = groups
        self.constant = model.base + local.free_score
        costs = [-(p + q) for group in groups for p, q in zip(group.envelope.p, group.envelope.q, strict=True)]
        deviations = [max(q, 0) for group in groups for q in group.envelope.q]
        if max(map(abs, costs), default=0) + max(deviations, default=0) >= 1 << 32:
            raise ValueError("group options exceed the experiment's exact LP arithmetic range")
        self.c = np.asarray(costs, dtype=np.int64)
        self.d = np.asarray(deviations, dtype=np.int64)
        sizes = np.asarray([len(group.envelope.q) for group in groups], dtype=np.int64)
        self.ends = np.cumsum(sizes, dtype=np.int64)
        self.starts = self.ends - sizes
        self.owner = np.repeat(np.arange(len(sizes)), sizes)
        self.index = np.arange(len(costs), dtype=np.int64)
        self.max_d = np.maximum.reduceat(self.d, self.starts)
        self.min_d = np.minimum.reduceat(self.d, self.starts)
        self.thresholds = np.unique(np.r_[0, self.d]).tolist()
        self.descending = np.argsort(-self.d, kind="stable")

    def fixed_threshold(self, threshold):
        values = self.c + np.maximum(self.d - threshold, 0)
        minima = np.minimum.reduceat(values, self.starts)
        return np.minimum.reduceat(
            np.where(values == minima[self.owner], self.index, len(self.c)), self.starts
        )

    def cost(self, choices, budget):
        deviations = sorted(map(int, self.d[choices]), reverse=True)
        return sum(map(int, self.c[choices])) + sum(deviations[:budget])

    def fractional_cost(self, weights, budget):
        ordered = weights[self.descending]
        used = np.cumsum(ordered)
        increments = np.diff(np.minimum(used, budget), prepend=0)
        return float(self.c @ weights + self.d[self.descending] @ increments)

    def integer_lp_bound(self, solver, base, clipped, lo, hi, budget, clique, high, low):
        # Verify an integer lower bound using rounded feasible Lagrange
        # multipliers. The group simplex and z's interval are minimized exactly.
        def multiplier(row, limit):
            if row is None:
                return 0
            dual = solver.getDualsolLinear(row)
            return round(DUAL_SCALE * min(limit, max(0, dual))) if isfinite(dual) else 0

        lam = np.asarray([multiplier(row, 1) for row in clique], dtype=np.int64)
        mu, nu = multiplier(high, 1 << 32), multiplier(low, 1 << 32)
        coefficients = base * DUAL_SCALE + clipped * lam[self.owner]
        if mu:
            coefficients += mu * (self.d > hi)
        if nu:
            coefficients -= nu * (self.d >= lo)
        numerator = budget * (lo * DUAL_SCALE - mu + nu)
        numerator += min(0, (budget * DUAL_SCALE - sum(map(int, lam))) * (hi - lo))
        numerator += sum(map(int, np.minimum.reduceat(coefficients, self.starts)))
        return -(-numerator // DUAL_SCALE)

    def interval(self, lo, hi, budget, deadline, integer=False):
        # The threshold optimality cuts are jointly feasible iff these two
        # conditions hold for the disjoint one-hot cliques.
        if np.count_nonzero(self.min_d > hi) > budget:
            return "infeasible", None, None, None, None
        if lo and np.count_nonzero(self.max_d >= lo) < budget:
            return "infeasible", None, None, None, None

        base = self.c + np.maximum(self.d - hi, 0)
        clipped = np.maximum(np.minimum(self.d, hi) - lo, 0)
        solver = scip_model()
        try:
            if not integer:
                solver.setPresolve(SCIP_PARAMSETTING.OFF)
                solver.setHeuristics(SCIP_PARAMSETTING.OFF)
            vtype = "B" if integer else "C"
            y = [solver.addVar(vtype=vtype, ub=1, obj=int(cost)) for cost in base]
            z = solver.addVar(ub=hi - lo, obj=budget)
            clique = []
            for start, end in zip(self.starts, self.ends, strict=True):
                solver.addCons(quicksum(y[start:end]) == 1)
                if clipped[end - 1]:
                    slack = solver.addVar(obj=1)
                    clique.append(solver.addCons(z + slack >= quicksum(
                        int(a) * v for a, v in zip(clipped[start:end], y[start:end], strict=True) if a
                    )))
                else:
                    clique.append(None)
            high, low = None, None
            if np.count_nonzero(self.max_d > hi) > budget:
                high = solver.addCons(-quicksum(y[j] for j in np.flatnonzero(self.d > hi)) >= -budget)
            if lo and np.count_nonzero(self.min_d >= lo) < budget:
                low = solver.addCons(quicksum(y[j] for j in np.flatnonzero(self.d >= lo)) >= budget)
            remaining = deadline - perf_counter()
            if remaining <= 0:
                return "timelimit", None, None, None, None
            solver.setRealParam("limits/time", remaining)
            solver.optimize()
            status = str(solver.getStatus())
            if status != "optimal":
                if status == "infeasible":
                    raise ArithmeticError("interval with feasible one-hot cuts was reported infeasible")
                return status, None, None, None, None
            solution = solver.getBestSol()
            weights = np.asarray([solver.getSolVal(solution, v) for v in y])
            value = solver.getSolObjVal(solution) + budget * lo
            threshold = solver.getSolVal(solution, z) + lo
            if integer:
                return status, None, value, weights, threshold
            bound = self.integer_lp_bound(solver, base, clipped, lo, hi, budget, clique, high, low)
            if bound > value + 1.00001:
                raise ArithmeticError(("LP dual evaluation exceeds the relaxation", bound, value))
            return status, bound, value, weights, threshold
        finally:
            solver.free()

    def solve(self, budget, deadline):
        self.original.check_budget(budget)
        if not self.groups:
            return self.recover(budget, np.empty(0, dtype=int), 0, 0, {})

        # There are at most Gamma selected deviations above this clique cap.
        cap = sorted(map(int, self.max_d), reverse=True)[budget] if budget < len(self.groups) else 0
        thresholds = self.thresholds[:bisect_right(self.thresholds, cap)]
        choice = self.fixed_threshold(cap)
        best = self.cost(choice, budget)
        counts = dict(thresholds=len(thresholds), lp_nodes=0, milp_nodes=0,
                      singleton_nodes=0, pruned_nodes=0)
        if budget == 0 or len(thresholds) == 1:
            return self.recover(budget, choice, best, best, counts)

        def consider(candidate):
            nonlocal best, choice
            cost = self.cost(candidate, budget)
            if cost < best:
                best, choice = cost, candidate
            return cost

        def round_cliques(weights):
            largest = np.maximum.reduceat(weights, self.starts)
            return np.minimum.reduceat(
                np.where(weights == largest[self.owner], self.index, len(self.c)), self.starts
            )

        consider(self.fixed_threshold(0))
        root = sum(map(int, np.minimum.reduceat(self.c + np.maximum(self.d - cap, 0), self.starts)))
        pending = [(root, 0, len(thresholds) - 1, False)]
        deferred = inf
        while pending:
            if perf_counter() >= deadline:
                break
            inherited, first, last, integer = heappop(pending)
            if inherited >= best:
                counts["pruned_nodes"] += 1
                continue
            lo, hi = thresholds[first], thresholds[last]
            if first == last:
                counts["singleton_nodes"] += 1
                consider(self.fixed_threshold(lo))
                continue

            counts["milp_nodes" if integer else "lp_nodes"] += 1
            status, bound, raw, weights, t = self.interval(lo, hi, budget, deadline, integer)
            if status == "infeasible":
                counts["pruned_nodes"] += 1
                continue
            if status != "optimal":
                if status != "timelimit":
                    raise RuntimeError(("SCIP interval status", status))
                deferred = min(deferred, inherited)
                break
            candidate = round_cliques(weights)
            cost = consider(candidate)
            if integer:
                if abs(cost - raw) > 1e-4:
                    raise ArithmeticError(("SCIP interval integer objective mismatch", cost, raw))
                continue
            bound = max(inherited, bound)
            if bound >= best:
                counts["pruned_nodes"] += 1
                continue
            if abs(self.fractional_cost(weights, budget) - raw) <= max(1e-6, 1e-4 * abs(raw)):
                heappush(pending, (bound, first, last, True))
                continue

            # Balance the relaxation's threshold against the interval midpoint.
            split_at = 0.5 * t + 0.25 * (lo + hi)
            pivot = max(first, min(last - 1, bisect_right(thresholds, split_at) - 1))
            heappush(pending, (bound, first, pivot, False))
            heappush(pending, (bound, pivot + 1, last, False))

        lower = min(best, deferred, pending[0][0] if pending else inf)
        return self.recover(budget, choice, best, lower, counts)

    def recover(self, budget, choice, cost, lower, counts):
        x = [0] * self.original.n
        write_free(self.local, x)
        for group, flat, start in zip(self.groups, choice, self.starts, strict=True):
            group.recovery.write(int(flat - start), self.local.components, x)
        value = self.constant - cost
        if audit(self.original, x, budget) != value:
            raise ArithmeticError("one-hot cost disagrees with recovered original decision")
        upper = self.constant - lower
        return dict(status="optimal" if value == upper else "RESOURCE_LIMIT", budget=budget,
                    objective=value, x=x, lower_bound=value, upper_bound=upper,
                    proves_optimality=value == upper, **counts)
