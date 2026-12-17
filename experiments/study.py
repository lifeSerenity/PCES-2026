"""Frozen-model, paired evaluation of PCES.

Run from the project root with ``python -m experiments.study run``.  Input file
I/O and independent replay checks are outside normal worker timing.  A hard
supervisor stop has a separate wall-clock origin and no fabricated witness.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
import random
import subprocess
import sys
from threading import Thread
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261111
THREAD_ENV = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
PANELS = ('primary', 'policy', 'opposed', 'full', 'centered', 'batch', 'coupled',
          'mechanism', 'merge', 'sensitivity', 'index')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_model(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def raw_value(payload, x, budget):
    """Independent integer audit, directly on input rows; no solver imports."""
    data, spec = payload['instance'], payload['spec']
    if len(x) != data['n'] or any(type(v) is not int or v not in (0, 1) for v in x):
        raise ArithmeticError('nonbinary or incomplete original decision')
    for row in data.get('constraints', []):
        value = sum(a*x[v] for v, a in zip(row['scope'], row['coeff'], strict=True))
        if ((row.get('lb') is not None and value < row['lb']) or
                (row.get('ub') is not None and value > row['ub'])):
            raise ArithmeticError(('original constraint violation', row.get('name')))
    groups = {}
    for source, group in zip(data.get('sources', []), spec['source_groups'], strict=True):
        groups[group] = groups.get(group, 0) + source.get('offset', 0) + sum(
            a*x[v] for v, a in zip(source['scope'], source['coeff'], strict=True))
    nominal = data.get('base_offset', 0) + sum(a*v for a, v in zip(data['b'], x, strict=True)) + sum(groups.values())
    return nominal - sum(sorted((max(0, v) for v in groups.values()), reverse=True)[:budget])


def raw_upper(payload):
    data = payload['instance']
    coefficients = list(data['b'])
    base = data.get('base_offset', 0)
    for source in data.get('sources', []):
        base += source.get('offset', 0)
        for v, a in zip(source['scope'], source['coeff'], strict=True):
            coefficients[v] += a
    return base + sum(max(0, a) for a in coefficients)


def missing_result(payload, budget, reason):
    return dict(status='RESOURCE_LIMIT', reason=reason, budget=budget, objective=None,
                x=None, lower_bound=None, upper_bound=raw_upper(payload), proves_optimality=False)


def check_record(payload, record, budgets, references):
    if len(record['results']) != len(budgets):
        raise ArithmeticError('result count differs from requested budgets')
    for budget, result in zip(budgets, record['results'], strict=True):
        lo, hi = result['lower_bound'], result['upper_bound']
        if (lo is None) != (result.get('x') is None):
            raise ArithmeticError('lower bound has no matching decision')
        if result.get('x') is not None:
            value = raw_value(payload, result['x'], budget)
            if value != lo or value != result['objective']:
                raise ArithmeticError('raw-row objective differs from returned objective')
        if hi is None or (lo is not None and lo > hi):
            raise ArithmeticError('invalid feasible-instance interval')
        if result.get('proves_optimality') and lo != hi:
            raise ArithmeticError('unclosed optimality claim')
        reference = references.get(str(budget))
        if reference is not None and (hi < reference or (lo is not None and lo > reference)):
            raise ArithmeticError('interval excludes archived certified optimum')


def compile_groups(model, local, guard):
    from pces.compiler import compile_group, profile_storage
    groups, storage = [], 0
    for gid in range(len(model.groups)):
        guard.check()
        guard.live_base = local.stats['local_states'] + storage
        group = compile_group(model, local, gid, guard)
        groups.append(group)
        storage += profile_storage(group)
    guard.live_base = 0
    guard.states(storage)
    return tuple(groups)


def profile_digest(groups):
    h = hashlib.sha256()
    for group in groups:
        h.update(json.dumps(list(zip(group.envelope.q, group.envelope.p)), separators=(',', ':')).encode())
        h.update(b'\n')
    return h.hexdigest()


def audit_groups(model, local, groups):
    count = 0
    for gid, group in enumerate(groups):
        components = [local.components[c] for c in local.group_components[gid]]
        variables = [v for c in components for v in c.variables]
        for index in sorted({0, len(group.envelope.q)//2, len(group.envelope.q)-1}):
            x = [0]*model.n
            group.recovery.write(index, local.components, x)
            p = sum(model.b[v]*x[v] for v in variables)
            q = model.offsets[gid] + sum(a*x[v] for v, a in model.rows[gid])
            if (q, p) != (group.envelope.q[index], group.envelope.p[index]):
                raise ArithmeticError('group recovery score mismatch')
            for component in components:
                for row in component.constraints:
                    value = sum(a*x[v] for v, a in zip(row.scope, row.coeff, strict=True))
                    if ((row.lb is not None and value < row.lb) or (row.ub is not None and value > row.ub)):
                        raise ArithmeticError('group recovery constraint violation')
            count += 1
    return count


@contextmanager
def merge_mode(method):
    import pces.pareto as pareto
    original = pareto.merge_profiles
    if method == 'sss':
        from experiments.sss import merge_sss
        pareto.merge_profiles = merge_sss
    try:
        yield
    finally:
        pareto.merge_profiles = original


def merge_trial(method, payload, limit):
    from pces import Limits, validate_and_freeze
    from pces.compiler import Guard, ResourceLimit, compile_locals
    model = validate_and_freeze(payload)
    limits = Limits(time_limit=limit, max_profile_states=24_000_000,
                    max_merge_candidates=1_000_000_000_000)
    # The stage comparator shares local states and starts at group compilation.
    local = compile_locals(model, Guard(limits))
    started = perf_counter()
    guard = Guard(limits, started)
    try:
        with merge_mode(method):
            groups = compile_groups(model, local, guard)
        seconds = perf_counter()-started
    except ResourceLimit as exc:
        return dict(seconds=perf_counter()-started, complete=False, reason=str(exc),
                    status='RESOURCE_LIMIT', timing_origin='group_compilation',
                    peak_logical_items=guard.peak_items)
    algorithms = {}
    for group in groups:
        for detail in group.merge_statistics:
            name = detail['algorithm']
            algorithms[name] = algorithms.get(name, 0)+1
    return dict(seconds=seconds, complete=True, status='optimal', timing_origin='group_compilation',
                states=sum(len(g.envelope.q) for g in groups),
                profile_sha256=profile_digest(groups), audited_group_states=audit_groups(model, local, groups),
                algorithm_calls=algorithms, peak_logical_items=guard.peak_items)


def execute(method, request):
    from pces import Limits, solve, solve_profile, solve_many, solve_conditioned, validate_and_freeze
    from pces.compiler import Guard, ResourceLimit, Unsupported, Infeasible, compile_locals, write_free
    from pces.model import audit
    from experiments.comparators import Native, ThresholdScan, compressed_model
    from experiments.scip_local_u0 import query as query_scip_local_u0
    if method in ('merge', 'sss'):
        return merge_trial(method, request['payload'], request['soft_seconds'])
    started = perf_counter()
    payload, budgets, limit = request['payload'], request['budgets'], request['soft_seconds']
    deadline = started + limit
    model = validate_and_freeze(payload)
    validated = perf_counter()
    guard = Guard(Limits(time_limit=limit), started)
    results, engine, native_free = [], None, None
    stage = {}

    def left(): return max(0.0, deadline-perf_counter())
    try:
        if method == 'scip_local_u0':
            if len(budgets) != 1:
                raise ValueError('SCIP-local + U0 is a single-budget comparator')
            result, native_free = query_scip_local_u0(model, budgets[0], guard, deadline)
            results.append(result)
        elif method == 'pces' and len(budgets) > 1:
            results = solve_many(model, budgets, limits=Limits(time_limit=left()))['results']
        elif method in ('pces', 'profile', 'generic', 'noreserve', 'no_mitm', 'rebuild', 'conditioned'):
            for budget in budgets:
                guard.check()
                limits = Limits(time_limit=left())
                if method == 'profile':
                    result = solve_profile(model, budget=budget, limits=limits)
                elif method == 'conditioned':
                    result = solve_conditioned(model, budget=budget, limits=limits, max_cutset=4)
                else:
                    kwargs = {}
                    if method == 'generic': kwargs['fast'] = False
                    if method == 'noreserve': kwargs['profile_fallback'] = False
                    if method == 'no_mitm': kwargs['mitm'] = False
                    result = solve(model, budget=budget, limits=limits, **kwargs)
                results.append(result)
        elif method == 'scan':
            engine = ThresholdScan(model, guard)
            stage['build_seconds'] = perf_counter()-validated
            for budget in budgets:
                guard.check()
                results.append(engine.solve(budget, guard))
        elif method == 'bnb':
            from experiments.threshold_bnb import ThresholdBnB
            local = compile_locals(model, guard)
            groups = compile_groups(model, local, guard)
            stage['shared_profile_seconds'] = perf_counter()-validated
            stage_begin = perf_counter()
            engine = ThresholdBnB(model, local, groups)
            for budget in budgets:
                guard.check()
                results.append(engine.solve(budget, deadline))
            stage['after_profile_seconds'] = perf_counter()-stage_begin
            stage['shared_profile_sha256'] = profile_digest(groups)
        elif method == 'scenario':
            from experiments.scenario import ScenarioCuts
            engine = ScenarioCuts(model)
            native_free = engine.solver
            stage['build_seconds'] = perf_counter()-validated
            for budget in budgets:
                guard.check()
                results.append(engine.solve(budget, deadline))
        else:
            if method == 'scip_local':
                transformed, local, mapping = compressed_model(model, guard)
                engine = Native(transformed, 'scip')
            else:
                engine = Native(model, method)
            if method in ('scip', 'scip_local'): native_free = engine.s
            stage['build_seconds'] = perf_counter()-validated
            for budget in budgets:
                guard.check()
                result = engine.solve(budget, left())
                if method == 'scip_local' and result['x'] is not None:
                    x = [0]*model.n
                    write_free(local, x)
                    for bit, (cid, index) in zip(result['x'], mapping, strict=True):
                        if bit:
                            mask = local.options[cid].masks[index]
                            for position, v in enumerate(local.components[cid].variables):
                                x[v] = (mask >> position) & 1
                    if audit(model, x, budget) != result['objective']:
                        raise ArithmeticError('compressed native recovery mismatch')
                    result['x'] = x
                    result['local_statistics'] = local.stats
                results.append(result)
    except (ResourceLimit, Unsupported, Infeasible) as exc:
        if isinstance(exc, Infeasible):
            raise ArithmeticError('Frozen feasible model declared infeasible') from exc
        stage['reason'] = str(exc)
    elapsed = perf_counter()-started
    if native_free is not None:
        native_free.free()
    for budget, result in zip(budgets, results):
        result['budget'] = budget
        result.pop('merge_statistics', None)
    for budget in budgets[len(results):]:
        results.append(missing_result(payload, budget, stage.get('reason', 'time_limit')))
    record = dict(seconds=elapsed, validation_seconds=validated-started, timing_origin='worker_end_to_end',
                  results=results, complete=all(r.get('proves_optimality', False) for r in results), **stage)
    check_record(payload, record, budgets, request.get('references', {}))
    return record


def worker(method):
    os.environ.update(THREAD_ENV)
    import psutil
    process = psutil.Process()
    process.cpu_affinity([process.cpu_affinity()[0]])
    # Import costs stay outside timing. All workers have the same comparator imports.
    import pces
    import experiments.comparators
    import experiments.scenario
    import experiments.threshold_bnb
    import experiments.sss
    import highspy
    from ortools.sat.python import cp_model
    print('READY', flush=True)
    for line in sys.stdin:
        try:
            result = execute(method, json.loads(line))
            print(json.dumps(result, separators=(',', ':')), flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps(dict(error=repr(exc))), flush=True)


class Worker:
    def __init__(self, method, output):
        self.method = method
        self.log = (output/(method+'_stderr.txt')).open('a', encoding='utf-8')
        env = {**os.environ, **THREAD_ENV}
        self.p = subprocess.Popen([sys.executable, '-B', '-m', 'experiments.study', 'worker', method],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, bufsize=1)
        self.queue = Queue()
        def read():
            for line in self.p.stdout:
                if line.strip() == 'READY' or line.startswith('{'):
                    self.queue.put(line.strip())
            self.queue.put(None)
        Thread(target=read, daemon=True).start()
        if self.queue.get(timeout=45) != 'READY':
            raise RuntimeError((method, 'worker startup failed'))

    def call(self, request):
        start = perf_counter()
        self.p.stdin.write(json.dumps(request, separators=(',', ':'))+'\n')
        self.p.stdin.flush()
        try:
            value = self.queue.get(timeout=max(30, 10*request['soft_seconds']))
        except Empty:
            self.p.kill()
            self.p.wait()
            if self.method in ('merge', 'sss'):
                return dict(complete=False, seconds=perf_counter()-start, timing_origin='supervisor_wall',
                            supervisor_timeout=True, reason='supervisor_timeout', status='RESOURCE_LIMIT')
            return dict(complete=False, seconds=perf_counter()-start, timing_origin='supervisor_wall',
                        supervisor_timeout=True, results=[missing_result(request['payload'], g, 'supervisor_timeout')
                                                         for g in request['budgets']])
        if value is None: raise RuntimeError((self.method, 'worker stopped'))
        result = json.loads(value)
        if 'error' in result: raise RuntimeError((self.method, result['error']))
        return result

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try: self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        self.log.close()


def machine():
    import psutil
    name = platform.processor()
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            name = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    return dict(cpu=name, memory_bytes=psutil.virtual_memory().total, logical_cpus=psutil.cpu_count(),
                affinity=[psutil.Process().cpu_affinity()[0]], python=sys.version, platform=platform.platform(),
                packages={p:importlib.metadata.version(p) for p in ('numpy','psutil','pyscipopt','highspy','ortools')})


def run(args):
    protocol = load(args.evidence/'protocol.json')
    if digest_file(args.evidence/'models.jsonl.gz') != protocol['model_archive_sha256']:
        raise ArithmeticError('frozen model archive changed')
    models = {r['id']:r['payload'] for r in rows(args.evidence/'models.jsonl.gz')}
    cases = [c for c in protocol['cases'] if c['panel'] == args.panel]
    if not cases: raise ValueError('empty panel')
    if args.matched:
        if args.panel != 'primary':
            raise ValueError('--matched requires --panel primary')
        from experiments.matched import METHODS, summarize
        cases = [dict(c, methods=list(METHODS)) for c in cases]
    output = args.output or args.evidence/'runs'/('matched' if args.matched else args.panel)
    output.mkdir(parents=True, exist_ok=False)
    sourcefiles = list((ROOT/'pces').glob('*.py'))+list((ROOT/'experiments').glob('*.py'))
    save(output/'freeze.json', dict(**machine(), seed=SEED, panel=args.panel, cases=cases,
        protocol_sha256=digest_file(args.evidence/'protocol.json'),
        code={p.relative_to(ROOT).as_posix():digest_file(p) for p in sorted(sourcefiles)}))
    methods = sorted({m for c in cases for m in c['methods']})
    workers = {m:Worker(m, output) for m in methods}
    from tests.oracles import tradeoff_case
    warm = dict(payload=tradeoff_case(), budgets=[1], soft_seconds=2, references={'1':4})
    rng = random.Random(SEED)
    rng.shuffle(cases)
    completed = 0
    try:
        for w in workers.values(): w.call(warm)
        with gzip.open(output/'calls.jsonl.gz', 'wt', encoding='utf-8') as stream:
            for index, case in enumerate(cases, 1):
                payload = models[case['id']]
                if digest_model(payload) != case['sha256']: raise ArithmeticError('input hash changed')
                request = dict(payload=payload, budgets=case['budgets'], soft_seconds=case['soft_seconds'],
                               references=case.get('references', {}))
                references = dict(case.get('references', {}))
                all_calls = []
                for repeat in range(case['repetitions']):
                    order = list(case['methods'])
                    rng.shuffle(order)
                    for method in order:
                        value = workers[method].call(request)
                        record = dict(case_id=case['id'], panel=args.panel, method=method, repeat=repeat, **value)
                        if method not in ('merge','sss'):
                            check_record(payload, value, case['budgets'], references)
                            for g, result in zip(case['budgets'],value['results'],strict=True):
                                if result.get('proves_optimality'):
                                    if str(g) in references and references[str(g)] != result['objective']:
                                        raise ArithmeticError('certified objectives disagree')
                                    references[str(g)] = result['objective']
                        stream.write(json.dumps(record, separators=(',', ':'))+'\n')
                        stream.flush()
                        all_calls.append(record)
                        if value.get('supervisor_timeout'):
                            workers[method].close()
                            workers[method] = Worker(method, output)
                            workers[method].call(warm)
                if args.panel == 'merge':
                    hashes = {r['profile_sha256'] for r in all_calls if r['complete']}
                    if len(hashes)>1: raise ArithmeticError('matched merge profiles disagree')
                else:
                    for r in all_calls: check_record(payload,r,case['budgets'],references)
                completed += len(all_calls)
                save(output/'progress.json',dict(configurations=index, calls=completed, last_case=case['id']))
                print(f'{args.panel}: {index}/{len(cases)} {case["id"]}',flush=True)
    finally:
        for w in workers.values(): w.close()
    save(output/'completed.json',dict(configurations=len(cases),calls=completed,calls_sha256=digest_file(output/'calls.jsonl.gz')))
    if args.matched:
        save(output/'matched_summary.json', summarize(args.evidence, output))


def smoke(args):
    from tests.oracles import tradeoff_case, random_separable, brute_force
    methods = ('pces','profile','generic','noreserve','no_mitm','rebuild','conditioned',
               'scan','scip','highs','cpsat','scip_local','scip_local_u0','scenario','bnb','merge','sss')
    output=args.output
    output.mkdir(parents=True,exist_ok=False)
    results={}
    for method in methods:
        worker=Worker(method,output)
        try:
            result=worker.call(dict(payload=tradeoff_case(),budgets=[1],soft_seconds=5,references={'1':4}))
            if not result['complete']: raise ArithmeticError((method,'tiny smoke not closed'))
            results[method]=result
        finally: worker.close()
    save(output/'smoke.json',dict(passed=True,methods=list(results),checks=len(results)))
    print('All method smoke checks passed',len(results),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    p=subs.add_parser('run');p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--panel',choices=PANELS,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--matched', action='store_true',
                   help='Compare PCES, SCIP-local and SCIP-local + U0 on the primary panel.')
    p=subs.add_parser('worker');p.add_argument('method')
    p=subs.add_parser('smoke');p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='worker':worker(args.method)
    elif args.command=='run':run(args)
    else:smoke(args)


if __name__=='__main__':main()

