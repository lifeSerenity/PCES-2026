"""Validated immutable integer model and independent original-row audit."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def integer(value, label):
    if type(value) is not int:
        raise ValueError(f'{label} must be a Python integer')
    return value


@dataclass(frozen=True, slots=True)
class Source:
    name: str
    scope: tuple[int, ...]
    coeff: tuple[int, ...]
    offset: int


@dataclass(frozen=True, slots=True)
class Constraint:
    name: str
    scope: tuple[int, ...]
    coeff: tuple[int, ...]
    lb: int | None
    ub: int | None


@dataclass(frozen=True, slots=True)
class Model:
    n: int
    b: tuple[int, ...]
    sources: tuple[Source, ...]
    constraints: tuple[Constraint, ...]
    base: int
    groups: tuple[str, ...]
    source_group_ids: tuple[int, ...]
    rows: tuple[tuple[tuple[int, int], ...], ...]
    offsets: tuple[int, ...]
    default_budget: int

    def check_budget(self, budget):
        integer(budget, 'budget')
        if not 0 <= budget <= len(self.groups):
            raise ValueError('budget must lie in [0, number of groups]')


def _aggregate(sources, gids, count):
    rows, offsets = [{} for _ in range(count)], [0] * count
    for source, gid in zip(sources, gids):
        offsets[gid] += source.offset
        row = rows[gid]
        for v, a in zip(source.scope, source.coeff):
            row[v] = row.get(v, 0) + a
    return (tuple(tuple((v, a) for v, a in sorted(row.items()) if a) for row in rows),
            tuple(offsets))


def validate_and_freeze(payload: dict[str, Any]) -> Model:
    """Copy input data; subsequent mutation of the caller's dict is harmless.

    Input is the canonical {'instance': ..., 'spec': ...} archive JSON schema.
    Unlike the float-based reference backend, this engine uses unbounded ints.
    """
    inst, spec = payload['instance'], payload['spec']
    n = integer(inst['n'], 'n')
    if n < 0 or len(inst['b']) != n:
        raise ValueError('invalid n or b length')
    b = tuple(integer(a, 'b') for a in inst['b'])
    base = integer(inst.get('base_offset', 0), 'base_offset')
    collections = []
    for kind in ('sources', 'constraints'):
        factors, names = [], set()
        for f in inst[kind]:
            name = f['name']
            if not isinstance(name, str) or name in names:
                raise ValueError(f'invalid or repeated {kind} name')
            names.add(name)
            scope = tuple(integer(v, 'scope') for v in f['scope'])
            coeff = tuple(integer(a, 'coefficient') for a in f['coeff'])
            if len(scope) != len(coeff) or len(set(scope)) != len(scope):
                raise ValueError('scope/coeff length mismatch or repeated variable')
            if any(v < 0 or v >= n for v in scope):
                raise ValueError('variable index out of range')
            if kind == 'sources':
                factors.append(Source(name, scope, coeff, integer(f.get('offset', 0), 'offset')))
            else:
                lb, ub = f.get('lb'), f.get('ub')
                for bound in (lb, ub):
                    if bound is not None:
                        integer(bound, 'constraint bound')
                if lb is not None and ub is not None and lb > ub:
                    raise ValueError('constraint lb exceeds ub')
                factors.append(Constraint(name, scope, coeff, lb, ub))
        collections.append(tuple(factors))
    sources, constraints = collections
    if 'gamma' in inst:
        gamma = integer(inst['gamma'], 'instance.gamma')
        if not 0 <= gamma <= len(sources):
            raise ValueError('invalid source-level gamma metadata')
    names = tuple(spec['source_groups'])
    if len(names) != len(sources) or any(not isinstance(g, str) or not g for g in names):
        raise ValueError('one nonempty string group id required per source')
    groups = tuple(dict.fromkeys(names))
    index = {g: i for i, g in enumerate(groups)}
    gids = tuple(index[g] for g in names)
    rows, offsets = _aggregate(sources, gids, len(groups))
    model = Model(n, b, sources, constraints, base, groups, gids, rows, offsets,
                  integer(spec['budget'], 'budget'))
    model.check_budget(model.default_budget)
    return model


def audit(model: Model, x, budget: int) -> int:
    """Check every original constraint and compute each original source once.

    This deliberately does not use aggregate rows, profiles, or event tables.
    """
    model.check_budget(budget)
    if len(x) != model.n or any(type(v) is not int or v not in (0, 1) for v in x):
        raise ArithmeticError('invalid recovered binary vector')
    for c in model.constraints:
        value = sum(a * x[v] for v, a in zip(c.scope, c.coeff))
        if ((c.lb is not None and value < c.lb) or
                (c.ub is not None and value > c.ub)):
            raise ArithmeticError(f'infeasible recovered vector: {c.name}')
    totals = [0] * len(model.groups)
    for s, gid in zip(model.sources, model.source_group_ids):
        totals[gid] += s.offset + sum(a * x[v] for v, a in zip(s.scope, s.coeff))
    nominal = model.base + sum(a * bit for a, bit in zip(model.b, x)) + sum(totals)
    penalty = sum(sorted((q for q in totals if q > 0), reverse=True)[:budget])
    return nominal - penalty


def condition(model: Model, fixed: dict[int, int]):
    """Exact substitution, preserving original source grouping and offsets."""
    for v, bit in fixed.items():
        if type(v) is not int or not 0 <= v < model.n or type(bit) is not int or bit not in (0, 1):
            raise ValueError('invalid conditioning assignment')
    remaining = tuple(v for v in range(model.n) if v not in fixed)
    remap = {v: i for i, v in enumerate(remaining)}
    sources, constraints = [], []
    for s in model.sources:
        offset = s.offset + sum(a * fixed[v] for v, a in zip(s.scope, s.coeff) if v in fixed)
        pairs = [(remap[v], a) for v, a in zip(s.scope, s.coeff) if v not in fixed and a]
        sources.append(Source(s.name, tuple(v for v, a in pairs), tuple(a for v, a in pairs), offset))
    for c in model.constraints:
        shift = sum(a * fixed[v] for v, a in zip(c.scope, c.coeff) if v in fixed)
        pairs = [(remap[v], a) for v, a in zip(c.scope, c.coeff) if v not in fixed and a]
        constraints.append(Constraint(c.name, tuple(v for v, a in pairs), tuple(a for v, a in pairs),
                                      None if c.lb is None else c.lb - shift,
                                      None if c.ub is None else c.ub - shift))
    rows, offsets = _aggregate(sources, model.source_group_ids, len(model.groups))
    conditioned = Model(len(remaining), tuple(model.b[v] for v in remaining), tuple(sources),
                        tuple(constraints), model.base + sum(model.b[v] * bit for v, bit in fixed.items()),
                        model.groups, model.source_group_ids, rows, offsets, model.default_budget)
    return conditioned, remaining


def nominal_upper_bound(model):
    coefficients = list(model.b)
    for row in model.rows:
        for v, a in row:
            coefficients[v] += a
    return model.base + sum(model.offsets) + sum(max(0, a) for a in coefficients)
