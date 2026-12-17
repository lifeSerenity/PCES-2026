"""Paired primary benchmark with the same extreme-response certificate in SCIP-local."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import geometric_mean, median

from experiments import study

METHODS = ('pces', 'scip_local', 'scip_local_u0')
PAIRS = (('scip_local', 'pces'), ('scip_local_u0', 'pces'), ('scip_local', 'scip_local_u0'))


def aggregate(cases):
    cases = list(cases)
    completed = {m: [c['median_seconds'][m] for c in cases if c['complete'][m]]
                 for m in METHODS}
    ratios = {}
    for a, b in PAIRS:
        values = [c['median_seconds'][a] / c['median_seconds'][b] for c in cases
                  if c['complete'][a] and c['complete'][b]]
        ratios[f'{a}/{b}'] = dict(
            common=len(values),
            GM=geometric_mean(values) if values else None,
            faster_denominator=sum(v > 1 for v in values),
            tie=values.count(1),
        )
    return dict(
        configurations=len(cases),
        complete={m: len(v) for m, v in completed.items()},
        ratios=ratios,
        median_of_config_medians_ms={m: 1000 * median(v) if v else None
                                     for m, v in completed.items()},
    )


def summarize(evidence, output):
    """Check every repeated call against the frozen model before comparing medians."""
    protocol = study.load(evidence / 'protocol.json')
    cases = {c['id']: c for c in protocol['cases'] if c['panel'] == 'primary'}
    archive = evidence / 'models.jsonl.gz'
    if study.digest_file(archive) != protocol['model_archive_sha256']:
        raise ArithmeticError('model archive checksum mismatch')
    models = {r['id']: r['payload'] for r in study.rows(archive) if r['id'] in cases}
    freeze = study.load(output / 'freeze.json')
    if freeze['protocol_sha256'] != study.digest_file(evidence / 'protocol.json'):
        raise ArithmeticError('matched protocol checksum mismatch')
    if freeze['cases'] != [dict(c, methods=list(METHODS)) for c in cases.values()]:
        raise ArithmeticError('matched cases differ from the primary protocol')

    completed = study.load(output / 'completed.json')
    calls = output / 'calls.jsonl.gz'
    if study.digest_file(calls) != completed['calls_sha256']:
        raise ArithmeticError('matched call archive checksum mismatch')
    grid = {(name, m, r) for name, c in cases.items() for m in METHODS
            for r in range(c['repetitions'])}
    if len(grid) != completed['calls'] or len(cases) != completed['configurations']:
        raise ArithmeticError('unexpected matched run size')
    grouped = defaultdict(list)
    for row in study.rows(calls):
        key = row['case_id'], row['method'], row['repeat']
        if row['panel'] != 'primary' or key not in grid:
            raise ArithmeticError(f'duplicate or unexpected matched call {key}')
        grid.remove(key)
        grouped[key[:2]].append(row)
    if grid:
        raise ArithmeticError('missing matched calls')

    details = {}
    checked = 0
    certificates, starts = Counter(), Counter()
    max_times = {m: 0.0 for m in METHODS}
    for name, case in cases.items():
        model = models[name]
        if study.digest_model(model) != case['sha256']:
            raise ArithmeticError(f'model checksum mismatch for {name}')
        budget, = case['budgets']
        refs = dict(case.get('references', {}))
        outcomes = set()
        times, complete = {}, {}
        for method in METHODS:
            records = grouped[name, method]
            elapsed = [r['seconds'] for r in records]
            if any(t <= 0 or not isfinite(t) for t in elapsed):
                raise ArithmeticError(f'invalid time for {name}')
            max_times[method] = max(max_times[method], max(elapsed))
            times[method] = median(elapsed)
            complete[method] = all(r['complete'] and r['seconds'] <= case['reporting_seconds']
                                   for r in records)
            for row in records:
                study.check_record(model, row, [budget], refs)
                result, = row['results']
                if (result['budget'] != budget or row['complete'] != bool(result.get('proves_optimality'))):
                    raise ArithmeticError(f'budget or completion mismatch for {name}')
                if result.get('x') is not None:
                    checked += 1
                if row['complete']:
                    refs[str(budget)] = result['objective']
                if method == 'scip_local_u0':
                    outcome = result.get('certificate_outcome', 'not_run')
                    if outcome in ('open', 'closed'):
                        lo, hi = result['certificate_lower'], result['certificate_upper']
                        if lo > hi or (lo == hi) != (outcome == 'closed'):
                            raise ArithmeticError(f'inconsistent certificate for {name}')
                        if str(budget) in refs and not lo <= refs[str(budget)] <= hi:
                            raise ArithmeticError(f'certificate excludes optimum for {name}')
                    outcomes.add(outcome)
                    certificates[outcome] += 1
                    starts[outcome] += int(result.get('mip_start_accepted', False))
        details[name] = dict(dataset=case['name'],
                             certificate_outcome=next(iter(outcomes)) if len(outcomes) == 1 else 'mixed',
                             median_seconds=times, complete=complete, objective=refs.get(str(budget)))

    groups = ['closed', 'open', 'skipped']
    groups.extend(sorted({c['certificate_outcome'] for c in details.values()} - set(groups)))
    strata = {g: aggregate(c for c in details.values() if c['certificate_outcome'] == g)
              for g in groups}
    strata['all'] = aggregate(details.values())
    datasets = {d: aggregate(c for c in details.values() if c['dataset'] == d)
                for d in sorted({c['dataset'] for c in details.values()})}
    return dict(configurations=len(details), calls=completed['calls'], checked_objectives=checked,
                hybrid_certificate_calls=dict(certificates), accepted_mip_starts=dict(starts),
                maximum_elapsed_seconds=max_times, strata=strata, datasets=datasets,
                calls_sha256=completed['calls_sha256'], cases=details)
