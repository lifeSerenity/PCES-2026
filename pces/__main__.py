"""Windows/Linux standard-library command line interface."""
import argparse
import json
from pathlib import Path

from . import (Limits, __version__, solve, solve_lazy, solve_many,
              solve_conditioned, solve_profile, solve_many_profile)


def main():
    parser=argparse.ArgumentParser(description='PCES: exact optimization under signed group withdrawals')
    parser.add_argument('--version',action='version',version='PCES '+__version__)
    parser.add_argument('model',type=Path,help='canonical model JSON')
    parser.add_argument('--mode',choices=['auto','profile','search','lazy','conditioned','batch','profile-batch'],default='auto')
    parser.add_argument('--budget',type=int)
    parser.add_argument('--budgets',help='comma-separated budgets for batch mode')
    parser.add_argument('--time-limit',type=float,default=60.)
    parser.add_argument('--max-component-states',type=int,default=1_000_000)
    parser.add_argument('--max-component-nodes',type=int,default=2_000_000,
                        help='maximum visited prefixes per block-enumerated component')
    parser.add_argument('--max-profile-states',type=int,default=2_000_000)
    parser.add_argument('--max-merge-candidates',type=int,default=2_000_000)
    parser.add_argument('--max-events',type=int,default=2_000_000)
    parser.add_argument('--no-mitm',action='store_true')
    parser.add_argument('--max-search-nodes',type=int,default=50000)
    parser.add_argument('--max-refinements',type=int)
    parser.add_argument('--refine-batch',type=int,default=8)
    parser.add_argument('--fixed-refine-batch',action='store_true')
    parser.add_argument('--max-search-candidates',type=int,default=128)
    parser.add_argument('--max-branches',type=int)
    parser.add_argument('--cutset',help='comma-separated variable indices; omitted means automatic search')
    parser.add_argument('--max-cutset',type=int,default=4)
    parser.add_argument('--no-prune',action='store_true',help='ablation: retain all same-load maxima')
    parser.add_argument('--generic',action='store_true',help='ablation: use exhaustive binary local enumeration')
    parser.add_argument('--no-profile-fallback',action='store_true',
                        help='ablation: disable time-reserved full compilation in automatic modes')
    parser.add_argument('--value-only',action='store_true',help='batch support values without witness recovery/audit')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.no_profile_fallback and args.mode not in ('auto','batch'):
        parser.error('--no-profile-fallback requires --mode auto or batch')
    if args.no_prune and args.mode in ('auto','search','batch'):
        parser.error('--no-prune applies to profile, profile-batch, lazy or conditioned mode')
    if args.value_only and args.mode != 'profile-batch':
        parser.error('--value-only requires --mode profile-batch')
    payload=json.loads(args.model.read_text(encoding='utf-8'))
    limits=Limits(time_limit=args.time_limit,max_component_states=args.max_component_states,
                  max_profile_states=args.max_profile_states,max_merge_candidates=args.max_merge_candidates,
                  max_events=args.max_events,max_component_nodes=args.max_component_nodes)
    common=dict(limits=limits,prune=not args.no_prune,fast=not args.generic)
    if args.mode in ('auto','search'):
        result=solve(payload,budget=args.budget,limits=limits,max_search_nodes=args.max_search_nodes,
                          strategy=args.mode,fast=not args.generic,mitm=not args.no_mitm,
                          profile_fallback=not args.no_profile_fallback)
    elif args.mode=='batch':
        if args.budgets is None:parser.error('--budgets is required')
        result=solve_many(payload,[int(x) for x in args.budgets.split(',')],limits=limits,fast=not args.generic,mitm=not args.no_mitm,profile_fallback=not args.no_profile_fallback)
    elif args.mode=='profile-batch':
        if args.budgets is None:parser.error('--budgets is required for batch mode')
        result=solve_many_profile(payload,[int(x) for x in args.budgets.split(',')],value_only=args.value_only,**common)
    elif args.mode=='lazy':
        result=solve_lazy(payload,budget=args.budget,max_refinements=args.max_refinements,
                          refine_batch=args.refine_batch,adaptive_batch=not args.fixed_refine_batch,**common)
    elif args.mode=='conditioned':
        cutset=None if args.cutset is None else ([int(x) for x in args.cutset.split(',')] if args.cutset else [])
        result=solve_conditioned(payload,budget=args.budget,cutset=cutset,max_cutset=args.max_cutset,
                                 max_branches=args.max_branches,engine='profile' if args.no_prune else 'auto',max_search_candidates=args.max_search_candidates,**common)
    else:
        result=solve_profile(payload,budget=args.budget,**common)
    output=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(output+'\n',encoding='utf-8')
        print(args.output)
    else:print(output)
    return 0 if result['status'] in ('optimal','completed','infeasible') else 2


if __name__=='__main__':raise SystemExit(main())
