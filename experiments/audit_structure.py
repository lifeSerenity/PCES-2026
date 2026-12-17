"""Untimed local-state diagnostics for the frozen primary configurations.

Run only after every timing panel has completed. This compiles local tables once
per primary model and obtains query route, merge and search counters from measured
records. It creates no new performance observations and runs no optimization query.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    values = list(values)
    return dict(min=min(values), median=statistics.median(values), max=max(values)) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root, evidence = args.project_root.resolve(), args.evidence.resolve()
    protocol = load(evidence/'protocol.json')
    panels = sorted({c['panel'] for c in protocol['cases']})
    missing = [p for p in panels if not (evidence/'runs'/p/'completed.json').is_file()]
    if missing:
        raise RuntimeError('Untimed local compilation must wait for all timing panels: '+', '.join(missing))
    freeze = load(evidence/'runs'/'primary'/'freeze.json')
    for relative, expected in freeze['code'].items():
        if digest(root/relative) != expected:
            raise ArithmeticError('frozen source checksum mismatch: '+relative)
    if digest(evidence/'models.jsonl.gz') != protocol['model_archive_sha256']:
        raise ArithmeticError('model archive checksum mismatch')
    sys.path.insert(0,str(root))
    from pces import Limits, validate_and_freeze
    from pces.compiler import Guard, compile_locals
    models = {r['id']:r['payload'] for r in rows(evidence/'models.jsonl.gz')}
    calls = defaultdict(list)
    for r in rows(evidence/'runs'/'primary'/'calls.jsonl.gz'):
        calls[(r['case_id'],r['method'])].append(r)
    output = []
    for case in (c for c in protocol['cases'] if c['panel']=='primary'):
        payload = models[case['id']]
        hashed = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if hashed != case['sha256']:
            raise ArithmeticError('model hash mismatch: '+case['id'])
        model = validate_and_freeze(payload)
        # The exact final compiler is used; time is deliberately not collected.
        local = compile_locals(model,Guard(Limits(time_limit=None)),prune=True,fast=True)
        sizes = [len(option.q) for option in local.options]
        histogram = Counter(sizes)
        nontrivial = sum(size>1 for size in sizes)
        default = []
        for call in sorted(calls[(case['id'],'pces')],key=lambda r:r['repeat']):
            result = call['results'][0]
            route = result.get('execution_route') or result.get('strategy')
            # A closed-form certificate performs no group merge or interval
            # search. Other missing counters remain unknown, never assumed zero.
            pair_count = result.get('pair_candidates')
            nodes = result.get('search_nodes')
            if route=='closed_form_certificate':
                pair_count,nodes=0,0
            elif route in ('cached_profile','profile','profile_direct','capped_profile_probe'):
                nodes=0 if nodes is None else nodes
            default.append(dict(repeat=call['repeat'],route=route,pair_candidates=pair_count,
                                search_nodes=nodes,objective=result['objective'],
                                complete=call['complete'],seconds=call['seconds']))
        profile_pairs = [r['results'][0]['pair_candidates'] for r in calls[(case['id'],'profile')]
                         if 'pair_candidates' in r['results'][0]]
        profile_states = [r['results'][0]['profile_states'] for r in calls[(case['id'],'profile')]
                          if 'profile_states' in r['results'][0]]
        profile_events = [r['results'][0]['event_count'] for r in calls[(case['id'],'profile')]
                          if 'event_count' in r['results'][0]]
        output.append(dict(id=case['id'],name=case['name'],n=case['n'],h=case['h'],
                           model_sha256=case['sha256'],binary_variables=model.n,
                           component_count=len(sizes),max_options=max(sizes,default=0),
                           local_size_histogram={str(k):v for k,v in sorted(histogram.items())},
                           nontrivial_components=nontrivial,
                           nontrivial_fraction=nontrivial/len(sizes) if sizes else 0,
                           local_states=sum(sizes),local_statistics=local.stats,
                           measured_default_calls=default,
                           default_pair_candidates=stats(r['pair_candidates'] for r in default if r['pair_candidates'] is not None),
                           default_pair_candidates_known_calls=sum(r['pair_candidates'] is not None for r in default),
                           default_search_nodes=stats(r['search_nodes'] for r in default if r['search_nodes'] is not None),
                           default_search_nodes_known_calls=sum(r['search_nodes'] is not None for r in default),
                           full_profile_pair_candidates=stats(profile_pairs),
                           full_profile_states=stats(profile_states),full_profile_events=stats(profile_events)))
    datasets = {}
    for name in sorted({c['name'] for c in output}):
        cs = [c for c in output if c['name']==name]
        total = sum(c['component_count'] for c in cs)
        datasets[name] = dict(
            configurations=len(cs),max_options=stats(c['max_options'] for c in cs),
            local_states=stats(c['local_states'] for c in cs),
            component_count=stats(c['component_count'] for c in cs),
            nontrivial_fraction=stats(c['nontrivial_fraction'] for c in cs),
            nontrivial_fraction_pooled=sum(c['nontrivial_components'] for c in cs)/total if total else 0,
            default_pair_candidates=stats(r['pair_candidates'] for c in cs for r in c['measured_default_calls'] if r['pair_candidates'] is not None),
            default_search_nodes=stats(r['search_nodes'] for c in cs for r in c['measured_default_calls'] if r['search_nodes'] is not None),
            full_profile_pair_candidates=stats(c['full_profile_pair_candidates']['median'] for c in cs if c['full_profile_pair_candidates']),
            max_options_configuration_counts=dict(Counter(str(c['max_options']) for c in cs)))
    result = dict(
        passed=True,configurations=len(output),scope='Untimed local compilation; query counters come from frozen measured calls.',
        max_options_configuration_counts=dict(Counter(str(c['max_options']) for c in output)),
        no_nontrivial_component_configs=sum(c['nontrivial_components']==0 for c in output),
        definitions=dict(
            nontrivial='A component whose final continuation-safe local table contains more than one state.',
            pair_candidates='Actual candidate checks reported by the final group merge; a closed-form certificate uses zero.',
            missing_counter='Unknown for a route that did not report it; never inferred as zero except a route performing no such operation.',
            full_profile_pair_candidates='Measured direct-profile control, separate from default PCES work.'),
        datasets=datasets,configs=output,
        model_archive_sha256=protocol['model_archive_sha256'],
        audit_implementation_sha256=digest(Path(__file__)))
    path = args.output or evidence/'structural_audit.json'
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(configurations=len(output),
                          max_options_configuration_counts=result['max_options_configuration_counts'],
                          no_nontrivial_component_configs=result['no_nontrivial_component_configs'],
                          output=str(path)),indent=2))


if __name__=='__main__':
    main()
