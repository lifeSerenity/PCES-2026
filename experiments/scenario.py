"""SCIP branch-and-cut on the original signed group withdrawal model."""

from math import ceil, isfinite
from time import perf_counter

from pyscipopt import Conshdlr, Model as SCIP, SCIP_RESULT, quicksum

from pces.model import audit, nominal_upper_bound


def scip_model():
    solver = SCIP()
    solver.hideOutput()
    solver.setIntParam("parallel/maxnthreads", 1)
    solver.setIntParam("randomization/randomseedshift", 20261109)
    solver.setRealParam("limits/gap", 0)
    solver.setRealParam("limits/absgap", 0)
    return solver


class WorstScenario(Conshdlr):
    def __init__(self, engine):
        self.engine = engine

    def violated(self, solution):
        engine = self.engine
        if not engine.budget or engine.full_constraint is not None:
            return None  # The two endpoint budgets have exact linear models.
        value = self.model.getSolVal
        loads = engine.group_values([value(solution, variable) for variable in engine.x])
        removed = engine.worst_groups(loads)
        worst = value(solution, engine.nominal) - sum(loads[g] for g in removed)
        if self.model.isFeasGT(value(solution, engine.eta), worst):
            return removed
        return None

    def conscheck(self, constraints, solution, checkintegrality, checklprows, printreason, completely):
        status = SCIP_RESULT.INFEASIBLE if self.violated(solution) is not None else SCIP_RESULT.FEASIBLE
        return {"result": status}

    def conssepalp(self, constraints, nusefulconss):
        scenario = self.violated(None)
        if scenario is None or scenario in self.engine.active:
            return {"result": SCIP_RESULT.DIDNOTFIND}
        self.engine.add_dynamic(scenario)
        return {"result": SCIP_RESULT.CONSADDED}

    def consenfolp(self, constraints, nusefulconss, solinfeasible):
        scenario = self.violated(None)
        if scenario is None:
            return {"result": SCIP_RESULT.FEASIBLE}
        if scenario not in self.engine.active:
            self.engine.add_dynamic(scenario)
            return {"result": SCIP_RESULT.CONSADDED}
        return {"result": SCIP_RESULT.INFEASIBLE}

    def consenfops(self, constraints, nusefulconss, solinfeasible, objinfeasible):
        return {"result": SCIP_RESULT.SOLVELP}

    def conslock(self, constraint, locktype, nlockspos, nlocksneg):
        # The missing scenario rows are global. Their two-sided locks also
        # protect linked decision variables during presolve.
        engine = self.engine
        locks = nlockspos + nlocksneg
        for variable in (engine.eta, engine.nominal, *engine.x):
            self.model.addVarLocksType(variable, locktype, locks, locks)


class ScenarioCuts:
    def __init__(self, model):
        self.original = model
        self.solver = solver = scip_model()
        solver.setBoolParam("misc/allowstrongdualreds", False)
        solver.setBoolParam("misc/allowweakdualreds", False)
        solver.setIntParam("misc/usesymmetry", 0)
        solver.setRealParam("numerics/feastol", 1e-7)
        self.x = [solver.addVar(vtype="B", name=f"x{i}") for i in range(model.n)]
        for constraint in model.constraints:
            expression = quicksum(a * self.x[i] for i, a in zip(constraint.scope, constraint.coeff))
            if constraint.lb == constraint.ub and constraint.lb is not None:
                solver.addCons(expression == constraint.lb)
            else:
                if constraint.lb is not None:
                    solver.addCons(expression >= constraint.lb)
                if constraint.ub is not None:
                    solver.addCons(expression <= constraint.ub)

        nominal_coefficients = list(model.b)
        for row in model.rows:
            for i, a in row:
                nominal_coefficients[i] += a
        self.upper = nominal_upper_bound(model)
        self.nominal = solver.addVar(lb=-solver.infinity(), ub=self.upper, name="nominal")
        # Every fixed binary assignment has an integer worst-case utility.
        self.eta = solver.addVar(vtype="I", lb=-solver.infinity(), ub=self.upper, name="eta")
        nominal = model.base + sum(model.offsets) + quicksum(
            a * v for a, v in zip(nominal_coefficients, self.x, strict=True) if a
        )
        solver.addCons(self.nominal == nominal)
        solver.setObjective(self.eta, "maximize")
        self.static = {(): self.add_cut(())}
        self.seen = {()}
        self.active = {()}
        self.full_constraint = None
        self.full_penalties = []
        self.budget = 0
        self.solved = False
        self.previous_x = self.seed(nominal_coefficients)
        self.handler = WorstScenario(self)
        solver.includeConshdlr(self.handler, "group_scenarios", "Budgeted signed group scenarios",
                              sepapriority=1_000_000, enfopriority=1_000_000, chckpriority=1_000_000,
                              sepafreq=1, needscons=False)

    def add_cut(self, scenario):
        withdrawn = sum(self.original.offsets[g] for g in scenario) + quicksum(
            a * self.x[i] for g in scenario for i, a in self.original.rows[g]
        )
        return self.solver.addCons(self.eta <= self.nominal - withdrawn)

    def group_values(self, x):
        return [offset + sum(a * x[i] for i, a in row)
                for offset, row in zip(self.original.offsets, self.original.rows, strict=True)]

    def worst_groups(self, loads):
        ordered = sorted(range(len(loads)), key=loads.__getitem__, reverse=True)
        return tuple(sorted(g for g in ordered[:self.budget] if loads[g] > 0))

    def seed(self, costs):
        # Cheap feasible incumbent when disjoint exactly-one rows are present.
        # Original-row auditing also handles additional coupling constraints.
        for choose_nominal in (True, False):
            x = [int(a > 0) for a in costs]
            for constraint in self.original.constraints:
                if constraint.lb == constraint.ub == 1 and constraint.coeff and all(
                    a == 1 for a in constraint.coeff
                ):
                    selected = max(constraint.scope, key=costs.__getitem__) if choose_nominal else constraint.scope[0]
                    for i in constraint.scope:
                        x[i] = int(i == selected)
            try:
                audit(self.original, x, 0)
            except ArithmeticError:
                continue
            return x
        return None

    def set_budget_endpoint(self):
        full = self.budget == len(self.original.groups) and self.budget > 0
        if full and self.full_constraint is None:
            # With no cap on the number of failures, the scenario maximum
            # separates into one positive part per original group.
            if not self.full_penalties:
                for offset, row in zip(self.original.offsets, self.original.rows, strict=True):
                    upper = max(0, offset + sum(max(a, 0) for _, a in row))
                    penalty = self.solver.addVar(ub=upper)
                    self.solver.addCons(penalty >= offset + quicksum(a * self.x[i] for i, a in row))
                    self.full_penalties.append(penalty)
            self.full_constraint = self.solver.addCons(self.eta <= self.nominal - quicksum(self.full_penalties))
        if not full and self.full_constraint is not None:
            self.solver.delCons(self.full_constraint)
            self.full_constraint = None

    def add_dynamic(self, scenario):
        self.add_cut(scenario)
        self.active.add(scenario)
        self.seen.add(scenario)

    def solve(self, budget, deadline):
        self.original.check_budget(budget)
        solver = self.solver
        if self.solved:
            solver.freeTransform()
        self.budget = budget
        self.set_budget_endpoint()
        valid = {scenario for scenario in self.seen if len(scenario) <= budget}
        for scenario in sorted(self.static.keys() - valid):
            solver.delCons(self.static.pop(scenario))
        for scenario in sorted(valid - self.static.keys()):
            self.static[scenario] = self.add_cut(scenario)
        warm_cuts = len(self.static) - 1
        self.active = set(self.static)

        # Reuse the previous binary decision at its exact value for the new budget.
        value, x = None, self.previous_x
        if x is not None:
            model = self.original
            values = self.group_values(x)
            scenario = self.worst_groups(values)
            if self.full_constraint is None and scenario not in self.static:
                self.static[scenario] = self.add_cut(scenario)
                self.active.add(scenario)
                self.seen.add(scenario)
            nominal = model.base + sum(a * bit for a, bit in zip(model.b, x)) + sum(values)
            value = audit(model, x, budget)
            solution = solver.createOrigSol()
            for variable, bit in zip(self.x, x, strict=True):
                solver.setSolVal(solution, variable, bit)
            for variable, load in zip(self.full_penalties, values):
                solver.setSolVal(solution, variable, max(0, load))
            solver.setSolVal(solution, self.nominal, nominal)
            solver.setSolVal(solution, self.eta, value)
            solver.addSol(solution)

        native = "timelimit"
        upper = self.upper
        nodes = 0
        remaining = deadline - perf_counter()
        if remaining > 0:
            solver.setRealParam("limits/time", remaining)
            solver.optimize()
            self.solved = True
            native = str(solver.getStatus())
            nodes = solver.getNNodes()
            dual = solver.getDualbound()
            if isfinite(dual) and abs(dual) < solver.infinity():
                upper = min(upper, ceil(dual + 1e-6))
            if solver.getNSols():
                solution = solver.getBestSol()
                candidate = [int(round(solver.getSolVal(solution, var))) for var in self.x]
                candidate_value = audit(self.original, candidate, budget)
                if value is None or candidate_value >= value:
                    x, value = candidate, candidate_value
                if native == "optimal":
                    raw = solver.getSolObjVal(solution)
                    if abs(raw - candidate_value) > 1e-4:
                        raise ArithmeticError(("SCIP scenario objective mismatch", raw, candidate_value))
                    upper = candidate_value
        if value is not None and value > upper:
            raise ArithmeticError(("SCIP scenario bound", value, upper))
        self.previous_x = x
        infeasible = native == "infeasible"
        if infeasible and x is not None:
            raise ArithmeticError("SCIP declared a model with a feasible witness infeasible")
        optimal = value is not None and value == upper
        return dict(status="infeasible" if infeasible else ("optimal" if optimal else "RESOURCE_LIMIT"),
                    budget=budget, objective=value, x=x, lower_bound=value,
                    upper_bound=None if infeasible else upper,
                    proves_optimality=infeasible or optimal, native_status=native,
                    native_nodes=int(nodes), warm_cuts=warm_cuts,
                    full_budget_direct=self.full_constraint is not None,
                    generated_cuts=len(self.active) - warm_cuts - 1)
