"""Audit and summarize frozen PCES experiments without running a solver.

Example:
  python -m experiments.summarize --evidence PATH

All speedups are baseline time / target time on configurations for which every
repeat of both methods certified all requested budgets by the reporting deadline.
Per-configuration times are medians. Paired-ratio quartiles instead use paired
repeat numbers. Neither statistic treats nested configurations as independent
population samples. Late return intervals are never presented as deadline bounds.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import importlib.util
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
import statistics
from datetime import datetime, timezone


SCHEMA_VERSION = 1
CORE_METHODS = {'pces', 'profile', 'generic', 'noreserve', 'no_mitm', 'rebuild', 'conditioned'}
METRICS = (
    'search_nodes', 'root_gap', 'peak_pending_nodes', 'bound_calls', 'range_queries',
    'merged_profile_states', 'exact_groups', 'searched_groups', 'audit_calls',
    'profile_states', 'pair_candidates', 'potential_pairs', 'skipped_pairs',
    'recovery_nodes', 'event_count', 'event_occurrences', 'hull_points',
    'peak_logical_items', 'local_seconds', 'merge_seconds', 'envelope_seconds',
    'compile_seconds', 'validation_seconds', 'build_seconds', 'shared_profile_seconds',
    'after_profile_seconds', 'evaluation_seconds', 'reconstruction_seconds',
    'audit_seconds', 'query_seconds', 'mitm_half_states', 'mitm_streamed_states',
    'component_count', 'local_states_raw', 'local_states', 'candidate_assignments',
    'exactly_one_components', 'binary_assignment_space', 'reduced_candidate_assignments',
    'local_enumeration_nodes', 'local_pruned_nodes', 'local_feasible_leaves',
    'exactly_one_blocks', 'block_compiled_components', 'local_cache_hits',
    'redundant_constraints_removed', 'states', 'audited_group_states',
    'scenario_count', 'scenario_rounds', 'threshold_nodes', 'mip_nodes',
)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def quantile(values, probability):
    """Linear interpolation at (n-1)*p, matching NumPy's default linear rule."""
    values = sorted(values)
    if not values:
        return None
    index = (len(values)-1)*probability
    lo, hi = math.floor(index), math.ceil(index)
    if values[lo] == values[hi]:
        return values[lo]
    if type(values[lo]) is int and type(values[hi]) is int:
        exact = Fraction(values[lo]) + (values[hi]-values[lo])*(Fraction(str(probability))*(len(values)-1)-lo)
        if exact.denominator == 1:
            return exact.numerator
        try:
            return float(exact)
        except OverflowError:
            return str(exact)
    return values[lo] + (values[hi]-values[lo])*(index-lo)


def distribution(values):
    values = list(values)
    if not values:
        return dict(n=0, min=None, q1=None, median=None, q3=None, max=None)
    return dict(n=len(values), min=min(values), q1=quantile(values, .25),
                median=quantile(values, .5), q3=quantile(values, .75), max=max(values))


def geometric_mean(values):
    values = list(values)
    if not values:
        return None
    if any(v <= 0 or not math.isfinite(v) for v in values):
        raise ArithmeticError('geometric mean requires finite positive observations')
    return math.exp(sum(math.log(v) for v in values)/len(values))


def interval_item(result, seconds, deadline, repeat, budget):
    lower, upper = result.get('lower_bound'), result.get('upper_bound')
    gap = None if lower is None or upper is None else upper-lower
    return dict(repeat=repeat, budget=budget, seconds=seconds,
                available_by_deadline=seconds <= deadline,
                objective=result.get('objective'), lower_bound=lower, upper_bound=upper,
                absolute_gap=gap,
                relative_gap=None if gap is None else gap/max(1, abs(lower)),
                has_incumbent=result.get('x') is not None,
                proves_optimality=bool(result.get('proves_optimality')),
                status=result.get('status'), reason=result.get('reason'))


def interval_summary(items):
    items = list(items)
    widths = [i['absolute_gap'] for i in items if i['absolute_gap'] is not None]
    relative = [i['relative_gap'] for i in items if i['relative_gap'] is not None]
    return dict(query_results=len(items),
                no_incumbent=sum(not i['has_incumbent'] for i in items),
                optimal=sum(i['proves_optimality'] for i in items),
                open_with_incumbent=sum(i['has_incumbent'] and not i['proves_optimality'] for i in items),
                absolute_gap=distribution(widths), relative_gap=distribution(relative))


def numeric_metrics(call):
    found = {}
    for key in METRICS:
        value = call.get(key)
        if type(value) is int or (type(value) is float and math.isfinite(value)):
            found.setdefault(key, []).append(value)
    for result in call.get('results', []):
        merged = {**result.get('local_statistics', {}), **result}
        for key in METRICS:
            value = merged.get(key)
            if type(value) is int or (type(value) is float and math.isfinite(value)):
                found.setdefault(key, []).append(value)
    return found


def summarize_method(case, calls):
    ordered = sorted(calls, key=lambda r: r['repeat'])
    deadline, repetitions = case['reporting_seconds'], case['repetitions']
    complete_set = len(ordered) == repetitions and {r['repeat'] for r in ordered} == set(range(repetitions))
    times = [r['seconds'] for r in ordered]
    intervals = [interval_item(result, r['seconds'], deadline, r['repeat'], budget)
                 for r in ordered for budget, result in zip(case['budgets'], r.get('results', []))]
    by_budget = {}
    for budget in case['budgets']:
        rows = [i for i in intervals if i['budget'] == budget]
        by_budget[str(budget)] = dict(
            objectives=sorted({r['objective'] for r in rows if r['objective'] is not None}),
            lower_bounds=[r['lower_bound'] for r in rows],
            upper_bounds=[r['upper_bound'] for r in rows],
            return_intervals=rows,
            return_summary=interval_summary(rows),
            deadline_summary=interval_summary(r for r in rows if r['available_by_deadline']),
            unavailable_by_deadline=sum(not r['available_by_deadline'] for r in rows))
    metrics = defaultdict(list)
    route_counts, stage_counts, stage_reasons, reasons = Counter(), Counter(), Counter(), Counter()
    stage_seconds = defaultdict(list)
    for call in ordered:
        call_reasons = set()
        for key, values in numeric_metrics(call).items():
            metrics[key].extend(values)
        if call.get('reason'):
            call_reasons.add(call['reason'])
        for result in call.get('results', []):
            route = result.get('execution_route') or result.get('strategy')
            if route:
                route_counts[route] += 1
            if result.get('reason'):
                call_reasons.add(result['reason'])
            for stage in result.get('routing_stages', []):
                phase = stage['phase']
                stage_counts[phase] += 1
                stage_seconds[phase].append(stage['seconds'])
                if stage.get('reason'):
                    stage_reasons[phase+':'+stage['reason']] += 1
        reasons.update(call_reasons)
    return dict(
        repetitions_expected=repetitions, calls=len(ordered), repeat_set_complete=complete_set,
        median_seconds=statistics.median(times) if times else None,
        min_seconds=min(times) if times else None, max_seconds=max(times) if times else None,
        timing=distribution(times), seconds_by_repeat={str(r['repeat']):r['seconds'] for r in ordered},
        returned_optimal_counts=sum(bool(r['complete']) for r in ordered),
        all_repeat_returned_optimal=complete_set and all(r['complete'] for r in ordered),
        complete_by_deadline=complete_set and all(r['complete'] and r['seconds'] <= deadline for r in ordered),
        ontime_calls=sum(r['seconds'] <= deadline for r in ordered),
        optimal_by_deadline_calls=sum(r['complete'] and r['seconds'] <= deadline for r in ordered),
        late_calls=sum(r['seconds'] > deadline for r in ordered),
        supervisor_timeouts=sum(bool(r.get('supervisor_timeout')) for r in ordered),
        timing_origins=dict(Counter(r['timing_origin'] for r in ordered)),
        no_incumbent_query_results=sum(not i['has_incumbent'] for i in intervals),
        unavailable_by_deadline_query_results=sum(not i['available_by_deadline'] for i in intervals),
        return_interval_summary=interval_summary(intervals),
        deadline_interval_summary=interval_summary(i for i in intervals if i['available_by_deadline']),
        by_budget=by_budget, route_counts=dict(route_counts), stage_counts=dict(stage_counts),
        stage_reasons=dict(stage_reasons), stage_seconds={k:distribution(v) for k,v in stage_seconds.items()},
        reason_counts=dict(reasons), stats={k:distribution(v) for k,v in metrics.items()},
        profile_hashes=sorted({r['profile_sha256'] for r in ordered if r.get('profile_sha256')}),
        merge_algorithm_counts=dict(sum((Counter(r.get('algorithm_calls', {})) for r in ordered), Counter())))


def compare(configs, target, baseline):
    ratios, paired, details = [], [], []
    population = [c for c in configs if target in c['methods'] and baseline in c['methods']]
    for c in population:
        a, b = c['methods'][target], c['methods'][baseline]
        if not (a['complete_by_deadline'] and b['complete_by_deadline']):
            continue
        ratio = b['median_seconds']/a['median_seconds']
        ratios.append(ratio)
        local = [b['seconds_by_repeat'][r]/t for r,t in a['seconds_by_repeat'].items()
                 if r in b['seconds_by_repeat']]
        paired.extend(local)
        details.append(dict(id=c['id'], name=c.get('name'), ratio=ratio,
                            target_median_seconds=a['median_seconds'],
                            baseline_median_seconds=b['median_seconds'],
                            paired_ratio_quartiles=distribution(local)))
    return dict(target=target, baseline=baseline, ratio_definition='baseline median / target median',
                configurations=len(population), common_completed_configs=len(details),
                excluded_configs=[c['id'] for c in population if not (
                    c['methods'][target]['complete_by_deadline'] and c['methods'][baseline]['complete_by_deadline'])],
                geometric_mean=geometric_mean(ratios), ratio_of_medians_distribution=distribution(ratios),
                target_faster_configs=sum(r > 1 for r in ratios), tied_configs=sum(r == 1 for r in ratios),
                paired_ratio_quartiles=distribution(paired), per_config_ratios=details)


def aggregate_method(configs, method):
    selected = [c for c in configs if method in c['methods']]
    ms = [c['methods'][method] for c in selected]
    intervals = [row for m in ms for b in m['by_budget'].values() for row in b['return_intervals']]
    medians = [m['median_seconds'] for m in ms if m['median_seconds'] is not None]
    times = [t for m in ms for t in m['seconds_by_repeat'].values()]
    stages = sum((Counter(m['stage_counts']) for m in ms), Counter())
    routes = sum((Counter(m['route_counts']) for m in ms), Counter())
    # All-repeat completion curve: failures stay in the denominator.
    completed_at = sorted(m['max_seconds'] for m in ms if m['all_repeat_returned_optimal'])
    counts = Counter(completed_at)
    cumulative = 0
    curve = [dict(seconds=0, configurations=0, fraction=0)]
    for seconds, count in sorted(counts.items()):
        cumulative += count
        curve.append(dict(seconds=seconds, configurations=cumulative, fraction=cumulative/len(ms)))
    observed_thresholds = sorted({c['reporting_seconds'] for c in selected})
    threshold_counts = {str(t):sum(m['all_repeat_returned_optimal'] and m['max_seconds'] <= t for m in ms)
                        for t in observed_thresholds}
    return dict(
        configurations=len(ms), complete_by_deadline=sum(m['complete_by_deadline'] for m in ms),
        returned_optimal_counts=sum(m['all_repeat_returned_optimal'] for m in ms),
        calls=sum(m['calls'] for m in ms),
        returned_optimal_calls=sum(m['returned_optimal_counts'] for m in ms),
        ontime_calls=sum(m['ontime_calls'] for m in ms),
        optimal_by_deadline_calls=sum(m['optimal_by_deadline_calls'] for m in ms),
        late_calls=sum(m['late_calls'] for m in ms),
        supervisor_timeouts=sum(m['supervisor_timeouts'] for m in ms),
        median_seconds=statistics.median(medians) if medians else None,
        medians=distribution(medians), call_times=distribution(times), max_seconds=max(times) if times else None,
        route_counts=dict(routes), stage_counts=dict(stages),
        reason_counts=dict(sum((Counter(m['reason_counts']) for m in ms), Counter())),
        deadline_interval_summary=interval_summary(i for i in intervals if i['available_by_deadline']),
        return_interval_summary=interval_summary(intervals),
        unavailable_by_deadline_query_results=sum(not i['available_by_deadline'] for i in intervals),
        no_incumbent_query_results=sum(not i['has_incumbent'] for i in intervals),
        completion_curve=curve, completion_curve_denominator=len(ms),
        all_repeat_completion_at_thresholds=threshold_counts)


def summarize_group(configs, target):
    methods = sorted({m for c in configs for m in c['methods']})
    pairs = {(target, b) for b in methods if b != target and target in methods}
    if 'profile' in methods and 'scan' in methods:
        pairs.add(('profile', 'scan'))
    return dict(configurations=len(configs),
                methods={m:aggregate_method(configs,m) for m in methods},
                ratios={b+'/'+a:compare(configs,a,b) for a,b in sorted(pairs)})


def make_tiers(panel, configs, target):
    groups = defaultdict(list)
    for c in configs:
        if panel == 'policy':
            groups['d='+str(c['block'])].append(c)
        elif panel == 'coupled':
            groups['cutset='+str(c['cutset'])].append(c)
        elif panel == 'mechanism':
            groups['family='+c['family']].append(c)
            groups['family='+c['family']+',size='+str(c['size'])].append(c)
        elif panel == 'merge':
            groups['family='+c['merge_family']].append(c)
        elif panel in ('primary','centered','batch','index','full','opposed'):
            groups['dataset='+c['name']].append(c)
        elif panel == 'sensitivity':
            groups['dataset='+c['name']].append(c)
    return {key:summarize_group(values,target) for key,values in sorted(groups.items())}


def index_variability(configs):
    names = sorted({c['name'] for c in configs})
    return dict(
        overall=compare(configs,'profile','scan'),
        by_dataset={n:compare([c for c in configs if c['name']==n],'profile','scan') for n in names},
        leave_one_dataset_out={n:compare([c for c in configs if c['name']!=n],'profile','scan') for n in names},
        interpretation='Descriptive fixed-suite sensitivity; nested prefixes/groupings are not independent samples.')


def sensitivity_effects(cases, grouped, models, study):
    """Score each perturbed-model decision in the unperturbed original model."""
    output = []
    sensitive = [c for c in cases if c['panel']=='sensitivity']
    for name in sorted({c['name'] for c in sensitive}):
        reference = next(c for c in sensitive if c['name']==name and c['variant']=='reference')
        ref_calls = grouped[(reference['id'],'profile')]
        if not ref_calls:
            continue
        original = models[reference['id']]
        gamma = reference['budgets'][0]
        ref_result = ref_calls[0]['results'][0]
        if not ref_result.get('proves_optimality'):
            raise ArithmeticError('Sensitivity reference did not certify its optimum: '+name)
        ref_x, optimum = ref_result['x'], ref_result['objective']
        pairs = [tuple(row['scope']) for row in original['instance'].get('constraints',[])
                 if len(row['scope'])==2 and row['coeff']==[1,1] and row.get('lb')==row.get('ub')==1]
        flattened = [v for pair in pairs for v in pair]
        if sorted(flattened)!=list(range(original['instance']['n'])):
            raise ArithmeticError('Sensitivity action pairs do not partition all variables: '+name)
        for case in (c for c in sensitive if c['name']==name):
            for call in sorted(grouped[(case['id'],'profile')],key=lambda r:r['repeat']):
                result = call['results'][0]
                x = result.get('x')
                row = dict(id=case['id'],name=name,variant=case['variant'],repeat=call['repeat'],
                           reference_case_id=reference['id'],reference_budget=gamma,
                           perturbed_budget=case['budgets'][0],reference_optimum=optimum,
                           perturbed_objective=result.get('objective'),
                           perturbed_certified=bool(result.get('proves_optimality')),
                           available_by_deadline=call['seconds']<=case['reporting_seconds'],
                           total_actions=len(pairs))
                if x is None:
                    row.update(reference_utility=None,reference_utility_loss=None,
                               reference_loss_fraction=None,changed_actions=None,
                               changed_action_fraction=None,changed_binary_variables=None)
                else:
                    utility = study.raw_value(original,x,gamma)
                    changed = sum(tuple(x[v] for v in pair)!=tuple(ref_x[v] for v in pair) for pair in pairs)
                    binary = sum(a!=b for a,b in zip(x,ref_x,strict=True))
                    if binary!=2*changed or utility>optimum:
                        raise ArithmeticError('Invalid sensitivity action or reference utility: '+case['id'])
                    row.update(reference_utility=utility,reference_utility_loss=optimum-utility,
                               reference_loss_fraction=(optimum-utility)/max(1,abs(optimum)),
                               changed_actions=changed,changed_action_fraction=changed/len(pairs),
                               changed_binary_variables=binary)
                output.append(row)
    return dict(
        definition='Evaluate each returned perturbed-model decision under its dataset reference model and reference budget.',
        changed_actions_definition='Count changed choices in the disjoint two-variable exactly-one rows; two changed bits equal one action.',
        rows=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow-partial', action='store_true', help='Inspect only completed panels; never read a live gzip stream.')
    args = parser.parse_args()
    root, evidence = args.project_root.resolve(), args.evidence.resolve()
    out = (args.output or evidence).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # study imports no solver at module import time. Its raw-row audit is separate
    # from pces.model.audit and is rerun here after measured calls have finished.
    spec = importlib.util.spec_from_file_location('frozen_study_audit', root/'experiments'/'study.py')
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    errors, warnings = [], []
    def require(condition, message):
        if not condition:
            errors.append(message)
        return condition
    protocol = load(evidence/'protocol.json')
    cases = protocol['cases']
    case_index = {c['id']:c for c in cases}
    require(len(case_index)==len(cases), 'duplicate protocol case ids')
    archive_hash = study.digest_file(evidence/'models.jsonl.gz')
    require(archive_hash==protocol['model_archive_sha256'], 'model archive checksum mismatch')
    raw_models = records(evidence/'models.jsonl.gz')
    models = {r['id']:r['payload'] for r in raw_models}
    require(len(models)==len(raw_models), 'duplicate model ids')
    require(set(models)==set(case_index), 'model/protocol id sets differ')
    input_hashes_checked = 0
    for c in cases:
        if c['id'] in models:
            require(study.digest_model(models[c['id']])==c['sha256'], 'model checksum mismatch: '+c['id'])
            input_hashes_checked += 1
    panels = sorted({c['panel'] for c in cases})
    all_calls, freezes, pending = [], {}, []
    code_identity = None
    freeze_checks = 0
    expected_by_panel = {}
    for panel in panels:
        pcases = [c for c in cases if c['panel']==panel]
        expected_calls = sum(len(c['methods'])*c['repetitions'] for c in pcases)
        expected_by_panel[panel] = dict(configurations=len(pcases),calls=expected_calls)
        folder = evidence/'runs'/panel
        if not (folder/'completed.json').is_file():
            pending.append(panel)
            continue
        completed, freeze = load(folder/'completed.json'), load(folder/'freeze.json')
        freezes[panel] = freeze
        require(freeze['panel']==panel, 'freeze panel mismatch: '+panel)
        require(freeze['protocol_sha256']==study.digest_file(evidence/'protocol.json'), 'protocol freeze mismatch: '+panel)
        require({c['id']:c for c in freeze['cases']}=={c['id']:c for c in pcases}, 'frozen cases mismatch: '+panel)
        require(completed['configurations']==len(pcases), 'completed configuration count mismatch: '+panel)
        require(completed['calls']==expected_calls, 'completed call count mismatch: '+panel)
        require(completed['calls_sha256']==study.digest_file(folder/'calls.jsonl.gz'), 'calls archive checksum mismatch: '+panel)
        if code_identity is None:
            code_identity = freeze['code']
        require(freeze['code']==code_identity, 'different measured source identities: '+panel)
        for relative, digest in freeze['code'].items():
            path = root/relative
            require(path.is_file() and study.digest_file(path)==digest, 'frozen source checksum mismatch: '+panel+':'+relative)
            freeze_checks += 1
        calls = records(folder/'calls.jsonl.gz')
        require(len(calls)==expected_calls, 'actual call count mismatch: '+panel)
        for call in calls:
            require(call['panel']==panel, 'call panel mismatch: '+panel)
        all_calls.extend(calls)
    if pending:
        warnings.append('Unfinished panels skipped: '+', '.join(pending))
    grouped = defaultdict(list)
    tuples = Counter()
    raw_decisions = query_results = no_incumbent = late_calls = hard_stops = optimal_results = 0
    return_open_results = 0
    # Certified values are reconciled by model fingerprint and budget, including
    # repeat configurations such as primary vs index.
    reference_values = {}
    reference_origins = defaultdict(list)
    for c in cases:
        for budget, value in c.get('references', {}).items():
            key = (c['sha256'], int(budget))
            require(key not in reference_values or reference_values[key]==value,
                    'archived references disagree: '+c['id']+':'+budget)
            reference_values[key] = value
            reference_origins[key].append('archive:'+c['id'])
    for call in all_calls:
        case_id, method, repeat = call['case_id'], call['method'], call['repeat']
        if not require(case_id in case_index, 'unknown case id: '+case_id):
            continue
        c = case_index[case_id]
        require(method in c['methods'], 'unexpected method: '+case_id+':'+method)
        require(type(repeat) is int and 0<=repeat<c['repetitions'], 'unexpected repeat: '+case_id)
        require(type(call['seconds']) in (int,float) and math.isfinite(call['seconds']) and call['seconds']>0,
                'nonpositive/nonfinite time: '+case_id+':'+method)
        tuples[(case_id,method,repeat)] += 1
        grouped[(case_id,method)].append(call)
        late_calls += call['seconds']>c['reporting_seconds']
        hard_stops += bool(call.get('supervisor_timeout'))
        if method in ('merge','sss'):
            require(not call.get('complete') or bool(call.get('profile_sha256')), 'completed merge lacks profile digest: '+case_id)
            continue
        try:
            study.check_record(models[case_id],call,c['budgets'],c.get('references',{}))
        except Exception as exc:
            errors.append('raw-row check '+case_id+':'+method+':'+str(repeat)+': '+str(exc))
        require(call['complete']==all(r.get('proves_optimality',False) for r in call.get('results',[])),
                'call completion flag mismatch: '+case_id+':'+method)
        for budget, result in zip(c['budgets'],call.get('results',[])):
            query_results += 1
            require(result.get('budget')==budget, 'returned budget mismatch: '+case_id+':'+method)
            if result.get('x') is not None:
                raw_decisions += 1
            else:
                no_incumbent += 1
            if result.get('proves_optimality'):
                optimal_results += 1
                key = (c['sha256'],budget)
                value = result['objective']
                require(key not in reference_values or reference_values[key]==value,
                        'cross-method/panel certified optimum mismatch: '+case_id+':'+method)
                reference_values[key] = value
                reference_origins[key].append(case_id+':'+method+':'+str(repeat))
            else:
                return_open_results += 1
            if method in CORE_METHODS and result.get('x') is not None:
                require(result.get('method')=='pces' and result.get('execution_mode') and result.get('execution_route'),
                        'solver or execution route missing: '+case_id+':'+method)
    require(all(v==1 for v in tuples.values()), 'duplicate measured call tuples')
    for panel in freezes:
        for c in (c for c in cases if c['panel']==panel):
            expected = {(c['id'],m,r) for m in c['methods'] for r in range(c['repetitions'])}
            require(all(tuples[x]==1 for x in expected), 'incomplete repeated-method grid: '+c['id'])
    # Recheck every interval against all certified values discovered in any method.
    interval_reference_checks = intervals_without_reference = 0
    for call in all_calls:
        c = case_index.get(call['case_id'])
        if c is None or call['method'] in ('merge','sss'):
            continue
        refs = {str(g):reference_values[(c['sha256'],g)] for g in c['budgets'] if (c['sha256'],g) in reference_values}
        interval_reference_checks += sum(str(g) in refs for g in c['budgets'])
        intervals_without_reference += sum(str(g) not in refs for g in c['budgets'])
        try:
            study.check_record(models[c['id']],call,c['budgets'],refs)
        except Exception as exc:
            errors.append('cross-method interval check '+c['id']+':'+call['method']+': '+str(exc))
    merge_checks = merge_cross_method_checks = 0
    for c in (c for c in cases if c['panel']=='merge' and 'merge' in freezes):
        hashes = {r['profile_sha256'] for m in c['methods'] for r in grouped[(c['id'],m)] if r.get('complete')}
        require(len(hashes)<=1, 'merge/SSS complete profiles differ: '+c['id'])
        if hashes:
            merge_checks += 1
        if all(any(r.get('complete') for r in grouped[(c['id'],m)]) for m in c['methods']):
            merge_cross_method_checks += 1
    summary_panels = {}
    for panel in panels:
        if panel not in freezes:
            continue
        configs = []
        for c in (c for c in cases if c['panel']==panel):
            meta = {k:v for k,v in c.items() if k!='methods'}
            meta['methods'] = {m:summarize_method(c,grouped[(c['id'],m)]) for m in c['methods']}
            configs.append(meta)
        target = {'index':'profile','coupled':'conditioned','merge':'merge','sensitivity':'profile'}.get(panel,'pces')
        group = summarize_group(configs,target)
        group.update(configs=configs,tiers=make_tiers(panel,configs,target),primary_target=target)
        if panel=='index':
            group['index_variability'] = index_variability(configs)
        if panel=='sensitivity':
            try:
                group['sensitivity_effects'] = sensitivity_effects(cases,grouped,models,study)
            except Exception as exc:
                errors.append('sensitivity reference audit: '+str(exc))
        summary_panels[panel] = group
    audit = dict(
        schema_version=SCHEMA_VERSION, generated_utc=datetime.now(timezone.utc).isoformat(),
        passed=not errors, complete=not pending, errors=errors, warnings=warnings,
        unfinished_panels=pending, expected_configurations=len(cases),
        expected_calls=sum(e['calls'] for e in expected_by_panel.values()),
        actual_calls=len(all_calls), unique_call_tuples=len(tuples),
        input_hashes_checked=input_hashes_checked, listed_source_hash_checks=freeze_checks,
        completed_panels=list(freezes), expected_by_panel=expected_by_panel,
        model_archive_sha256=archive_hash, protocol_sha256=study.digest_file(evidence/'protocol.json'),
        audit_implementation_sha256=study.digest_file(Path(__file__)),
        raw_validation=dict(returned_query_results=query_results,original_decisions_checked=raw_decisions,
                            no_incumbent_results=no_incumbent,certified_query_results=optimal_results,
                            unclosed_query_results=return_open_results,
                            interval_reference_checks=interval_reference_checks,
                            intervals_without_reference=intervals_without_reference,
                            certified_model_budget_pairs=len(reference_values),
                            late_calls=late_calls,supervisor_timeouts=hard_stops,
                            merge_profile_identity_configurations=merge_cross_method_checks,
                            merge_configurations_with_any_complete_profile=merge_checks),
        scope='Archived returned decisions and bounds; no solver or performance experiment was rerun.',
        reference_values=[dict(model_sha256=key[0],budget=key[1],objective=value,
                               certifications=len(reference_origins[key]))
                          for key,value in sorted(reference_values.items())])
    summary = dict(
        schema_version=SCHEMA_VERSION,
        complete=not pending, audit_passed=not errors,
        conventions=dict(
            speedup='Geometric mean of baseline/target median-time ratios on common all-repeat deadline-certified configurations.',
            quartiles='Linear quantiles of paired baseline/target call-time ratios, using equal repeat indices.',
            config_completion='Every requested budget in every repetition has an optimality certificate and call seconds <= reporting_seconds.',
            returned_optimal_counts='Aggregate method field counts configurations with all repetitions certified, regardless of time.',
            deadline_intervals='Only intervals returned by the reporting deadline; late-return intervals are unavailable at that deadline.',
            relative_gap='(upper_bound-lower_bound)/max(1,abs(lower_bound)); undefined without an incumbent.',
            completion_curve='All-repeat certification time equals maximum repeated call time; noncertified configurations stay in denominator.',
            timings='Actual measured seconds, including supervisor-wall hard stops, without deadline clipping.',
            inference='Fixed-suite descriptive summaries; no independence-based confidence intervals across nested configurations.'),
        audit_totals=audit['raw_validation'],
        hardware={k:next(iter(freezes.values()))[k] for k in (
            'cpu','memory_bytes','logical_cpus','affinity','python','platform','packages')} if freezes else {},
        panels=summary_panels)
    save(out/'audit.json',audit)
    save(out/'summary.json',summary)
    print(json.dumps(dict(audit_passed=audit['passed'],complete=audit['complete'],
                          panels=len(summary_panels),calls=len(all_calls),
                          original_decisions_checked=raw_decisions,errors=len(errors),
                          output=str(out)),indent=2))
    if errors:
        raise SystemExit(1)
    if pending and not args.allow_partial:
        raise SystemExit(2)


if __name__=='__main__':
    main()
