"""Construct the study inputs from calibrated dataset scores.

Model-generation rules are fixed by the distributed protocol. Each reconstructed
canonical model must match its recorded hash. No performance records are reused.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from math import ceil
from pathlib import Path
import random
import numpy as np

SCORES = Path('data/scores')
RECORDS = 192


def score_path(name):
    return SCORES / (name + '_scores.npz')


def payload(name,n,h,start=0,scale=1,center=False,cutset=0):
    with np.load(score_path(name)) as a:
        p = a['protected'][start:start+n].copy()
        q = a['uncertain'][start:start+n].copy()*scale
        seg = a['segment'][start:start+n]
    n,k = p.shape
    b = p.ravel().tolist(); sources=[]; constraints=[]; groups=[]; gid=-1; used=0; last=None
    group_rows=[]
    for r in range(n):
        if used>=h or seg[r]!=last:
            gid+=1; used=0; group_rows.append([])
        used+=1; last=seg[r]; group_rows[-1].append(r)
        scope = list(range(r*k,(r+1)*k))
        sources.append(dict(name=f's{r}',scope=scope,coeff=q[r].tolist(),offset=0))
        groups.append(f'g{gid}')
        constraints.append(dict(name=f'choose{r}',scope=scope,coeff=[1]*k,lb=1,ub=1))
    if center:
        protected = p.argmax(axis=1); nominal = (p+q).argmax(axis=1)
        for rows in group_rows:
            total = sum(int(q[r,protected[r]])+int(q[r,nominal[r]]) for r in rows)
            sources[rows[0]]['offset'] = -round(total/2)
    reward = max(1,round(float(np.median(np.abs(p)))))
    for j in range(cutset): b.append(reward)
    for r in range(n):
        if cutset:
            constraints.append(dict(name=f'gate{r}',scope=[r*k,n*k+r%cutset],coeff=[1,1],lb=None,ub=1))
    return dict(instance=dict(name=f'{name}_n{n}_h{h}_s{start}_a{scale}_center{int(center)}_c{cutset}',n=len(b),b=b,
        sources=sources,constraints=constraints,base_offset=0),spec=dict(source_groups=groups,budget=max(1,(gid+10)//10)))

def original_actions(protected, uncertain):
    primary = int(np.argmax(protected))
    alternate = max((k for k in range(len(uncertain)) if k != primary),
                    key=lambda k: (uncertain[k], -k))
    return primary, alternate

def allowed_subsets(width):
    if width == 1:
        return ((), (0,))
    middle = width // 2
    return tuple(choice for choice in combinations(range(width), middle)
                 if width < 4 or (
                     sum(i < middle for i in choice) <= ceil(middle / 2)
                     and sum(i >= middle for i in choice) <= ceil((width - middle) / 2)))

def policy_payload(case):
    name, start, width, block = (case[k] for k in ("name", "start", "width", "block"))
    stop = start + RECORDS
    with np.load(score_path(name)) as data:
        protected = data["protected"][start:stop]
        uncertain = data["uncertain"][start:stop]
        segments = data["segment"][start:stop]
    if len(protected) != RECORDS:
        raise ValueError("held-out window is incomplete")
    p, q = [], []
    quantum = case["quantum"]
    for protected_row, uncertain_row in zip(protected, uncertain, strict=True):
        actions = original_actions(protected_row, uncertain_row)
        if case.get("opposed", False):
            first, second = actions
            protected_margin = max(1, int(protected_row[first] - protected_row[second]))
            uncertain_margin = max(1, abs(int(uncertain_row[first] - uncertain_row[second])))
            p.append([protected_margin, 0])
            q.append([0, protected_margin + uncertain_margin])
        else:
            p.append([quantum * round(int(protected_row[k]) / quantum) for k in actions])
            q.append([quantum * round(case["scale"] * int(uncertain_row[k]) / quantum) for k in actions])

    groups, group_rows, constraints, sources = [], [], [], []
    for r, segment in enumerate(segments):
        if r == 0 or segment != segments[r-1] or len(group_rows[-1]) == width:
            group_rows.append([])
        group_rows[-1].append(r)
        groups.append(f"g{len(group_rows)-1}")
        slots = [2*r, 2*r+1]
        constraints.append(dict(name=f"choose{r}", scope=slots, coeff=[1, 1], lb=1, ub=1))
        sources.append(dict(name=f"source{r}", scope=slots, coeff=q[r], offset=0))

    for rows in group_rows:
        sum_loads = 0
        for begin in range(0, len(rows), block):
            local_rows = rows[begin:begin+block]
            size = len(local_rows)
            middle = size // 2
            alternate = [2*r+1 for r in local_rows]
            if size >= 2:
                constraints.append(dict(name=f"quota{local_rows[0]}", scope=alternate,
                                        coeff=[1]*size, lb=middle, ub=middle))
            if size >= 4:
                for half, variables in enumerate((alternate[:middle], alternate[middle:])):
                    constraints.append(dict(name=f"cap{local_rows[0]}_{half}", scope=variables,
                                            coeff=[1]*len(variables), lb=None, ub=ceil(len(variables)/2)))
            choices = allowed_subsets(size)
            for multiplier in (0, 1):
                extreme = max(choices, key=lambda c: sum(p[r][int(i in c)] + multiplier*q[r][int(i in c)]
                                                         for i, r in enumerate(local_rows)))
                sum_loads += sum(q[r][int(i in extreme)] for i, r in enumerate(local_rows))
        sources[rows[0]]["offset"] = -round(sum_loads / 2)

    return dict(instance=dict(name=case["id"], n=2*RECORDS,
                              b=[value for row in p for value in row],
                              sources=sources, constraints=constraints, base_offset=0),
                spec=dict(source_groups=groups, budget=ceil(len(group_rows)/4)))

def add_persistence_rule(model):
    instance = model["instance"]
    by_group = {}
    for source, group in zip(instance["sources"], model["spec"]["source_groups"], strict=True):
        vacant, occupied = source["scope"]
        by_group.setdefault(group, []).append(occupied)
    triples = []
    for occupied in by_group.values():
        for i in range(0, len(occupied) - 2, 3):
            triple = occupied[i:i + 3]
            name = f"persist{len(triples)}"
            instance["constraints"].extend((
                dict(name=f"{name}_up", scope=triple, coeff=[-1, 1, -1], lb=None, ub=0),
                dict(name=f"{name}_down", scope=triple, coeff=[1, -1, 1], lb=None, ub=1),
            ))
            triples.append(triple)
    return triples


def construct(case):
    """Rebuild a canonical input without importing any optimization routine."""
    if case['panel'] in ('policy', 'opposed', 'sensitivity'):
        row = dict(case)
        if row['id'].startswith('decision_'):
            row['id'] = row['id'][len('decision_'):]
        if row['id'].startswith('sensitivity_'):
            row['id'] = row['id'][len('sensitivity_'):]
        return policy_payload(row)
    if 'family' in case:
        from tests.design_cases import (regular_merge, irregular_merge,
                                       quadratic_output, frontiers_case)
        family, size = case['family'], case['size']
        if family == 'regular': return regular_merge(size)
        if family == 'irregular': return irregular_merge(size, case['seed'])
        if family == 'quadratic': return quadratic_output(size)
        if family != 'partition': raise ValueError(('unknown family', family))
        rng = random.Random(case['seed'])
        weights = [rng.randint(1_000_000, 100_000_000) for _ in range(size)]
        return frontiers_case([[(w, 0), (0, w)] for w in weights],
                              f"partition_{size}_{case['seed']}")
    arguments = {k: case[k] for k in ('name','n','h','start','scale','center','cutset') if k in case}
    if case['panel'] == 'full': arguments['n'] = case['records']
    result = payload(**arguments)
    if case['panel'] == 'full' or case['id'].startswith('merge_policy_'):
        add_persistence_rule(result)
    return result


def model_hash(value):
    text = json.dumps(value, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def freeze(args):
    global SCORES
    SCORES = args.scores.resolve()
    protocol = json.loads(args.protocol.read_text(encoding='utf-8'))
    cases = [c for c in protocol['cases']
             if args.include_gas or not c.get('requires_local_gas', False)]
    if args.output.exists():
        raise FileExistsError('Choose a new output directory; an existing archive is never overwritten')
    # Build and validate before creating the output, so an input mismatch leaves no partial release.
    models, new_cases, changed = [], [], []
    for original in cases:
        case = dict(original)
        model = construct(case)
        actual = model_hash(model)
        if actual != case['sha256']:
            if not args.allow_new_inputs:
                raise ArithmeticError((case['id'], 'canonical input differs from frozen study',
                                       case['sha256'], actual))
            changed.append(case['id'])
            case['archived_sha256'] = case['sha256']
            case['sha256'] = actual
            case['references'] = {}
        models.append(dict(id=case['id'], payload=model))
        new_cases.append(case)
    args.output.mkdir(parents=True)
    path = args.output/'models.jsonl.gz'
    with gzip.open(path, 'wt', encoding='utf-8') as stream:
        for row in models:
            stream.write(json.dumps(row, separators=(',', ':'))+'\n')
    protocol['cases'] = new_cases
    protocol['model_archive_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    restricted = sorted({c.get('name') for c in new_cases} & {'har', 'gas'})
    protocol['data_scope'] = ('Local models derived from ' + ', '.join(restricted) + '. Keep these files local.'
                              if restricted else
                              'Public models. See DATA_SOURCES.md for attribution.')
    protocol['reconstruction'] = dict(
        template_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        score_sha256={name: hashlib.sha256(score_path(name).read_bytes()).hexdigest()
                      for name in sorted({c['name'] for c in new_cases if c.get('name')})},
        include_gas=args.include_gas, changed_inputs=changed,
        matches_canonical_study=not changed,
        scope='local' if restricted else 'public', local_only_datasets=restricted)
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    print(f'Frozen {len(models)} inputs; {len(changed)} changed canonical models. Output: {args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=Path('experiments/protocol.json'))
    parser.add_argument('--scores', type=Path, default=Path('data/scores'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-gas', action='store_true',
                        help='Use a locally authorized Gas score file. The resulting inputs remain local.')
    parser.add_argument('--allow-new-inputs', action='store_true',
                        help='Create a distinct new study if reconstructed scores differ; clear unmatched reference optima.')
    freeze(parser.parse_args())


if __name__ == '__main__':
    main()
