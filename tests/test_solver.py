import copy
import unittest

from pces import (Limits, audit, compile_profile as prepare, solve_profile as solve, solve_lazy, solve_many_profile as solve_many,
                           solve_conditioned, validate_and_freeze)
from pces.envelope import Envelope, Curve
from pces.compiler import Guard
from .oracles import brute_force, random_separable, raw_value, tradeoff_case, coupled_case, two_tradeoffs


class ExactSolverTests(unittest.TestCase):
    def check_result(self, data, result, optimum, budget=None):
        if optimum is None:
            self.assertEqual(result['status'],'infeasible')
            return
        self.assertEqual(result['status'],'optimal',result)
        self.assertEqual(result['objective'],optimum)
        self.assertEqual(raw_value(data,result['x'],budget),optimum)
        self.assertEqual(result['absolute_gap'],0)

    def test_random_separable(self):
        for seed in range(250):
            data=random_separable(seed)
            expected,_=brute_force(data)
            for fn in (solve,solve_lazy):
                with self.subTest(seed=seed,method=fn.__name__):
                    self.check_result(data,fn(data),expected)
            if seed%10==0:
                self.check_result(data,solve(data,prune=False),expected)

    def test_all_budgets_reuse(self):
        for seed in range(30):
            data=random_separable(1000+seed)
            count=len(set(data['spec']['source_groups']))
            result=solve_many(data,range(count+1))
            if result['status']=='infeasible':
                self.assertIsNone(brute_force(data)[0]);continue
            self.assertEqual(result['status'],'completed')
            for gamma,r in enumerate(result['results']):
                self.check_result(data,r,brute_force(data,gamma)[0],gamma)

    def test_lazy_open_gap_and_refinement(self):
        data=tradeoff_case()
        partial=solve_lazy(data,max_refinements=0)
        self.assertEqual(partial['status'],'FEASIBLE_LIMIT')
        self.assertEqual((partial['lower_bound'],partial['upper_bound']),(0,10))
        self.assertFalse(partial['proves_optimality'])
        result=solve_lazy(data)
        self.check_result(data,result,4)
        self.assertEqual(result['refined_groups'],1)

    def test_unsafe_nonnegative_threshold_counterexample(self):
        data=dict(instance=dict(n=1,b=[1],gamma=0,base_offset=0,constraints=[],
                                sources=[dict(name='s',scope=[0],coeff=[-2],offset=3)]),
                  spec=dict(source_groups=['g'],budget=1))
        self.check_result(data,solve(data),1)
        self.assertEqual(solve(data)['x'],[1])

    def test_constant_groups_and_negative_loads(self):
        data=dict(instance=dict(n=0,b=[],gamma=0,base_offset=3,constraints=[],
                                sources=[dict(name='a',scope=[],coeff=[],offset=10),
                                         dict(name='b',scope=[],coeff=[],offset=-7)]),
                  spec=dict(source_groups=['a','b'],budget=2))
        for gamma,expected in [(0,6),(1,-4),(2,-4)]:
            self.check_result(data,solve(data,budget=gamma),expected,gamma)
            self.check_result(data,solve_lazy(data,budget=gamma),expected,gamma)

    def test_empty_model_and_infeasibility(self):
        data=dict(instance=dict(n=0,b=[],sources=[],constraints=[],gamma=0,base_offset=9),
                  spec=dict(source_groups=[],budget=0))
        self.check_result(data,solve(data),9)
        data['instance']['constraints']=[dict(name='c',scope=[],coeff=[],lb=1,ub=2)]
        self.assertEqual(solve(data)['status'],'infeasible')
        self.assertEqual(solve_conditioned(data)['status'],'infeasible')

    def test_zero_coefficient_constraint_scope(self):
        data=coupled_case(41)
        for c in data['instance']['constraints']:
            c['coeff'][0]=0
        self.check_result(data,solve(data),brute_force(data)[0])

    def test_cutset_automatic_and_manual(self):
        for seed in range(20):
            data=coupled_case(seed)
            self.assertEqual(solve(data)['status'],'UNSUPPORTED')
            expected,_=brute_force(data)
            for cutset in (None,[0]):
                result=solve_conditioned(data,cutset=cutset,max_cutset=2)
                self.check_result(data,result,expected)

    def test_conditioning_limits_and_cache(self):
        data=coupled_case(9); expected,_=brute_force(data)
        for count in [0,1]:
            r=solve_conditioned(data,cutset=[0],max_branches=count)
            self.assertGreaterEqual(r['upper_bound'],expected)
            if r['objective'] is not None:
                self.assertLessEqual(r['objective'],expected)
        # Add a component unaffected by the cutset; star leaves themselves change bounds.
        data['instance']['n']+=1
        data['instance']['b'].append(1)
        result=solve_conditioned(data,cutset=[0])
        self.assertGreater(result['local_cache_hits'],0)

    def test_resource_limits_never_false_optimal(self):
        data=tradeoff_case()
        for limits in [Limits(time_limit=0),Limits(max_component_states=1),
                       Limits(max_profile_states=1)]:
            r=solve(data,limits=limits)
            self.assertEqual(r['status'],'RESOURCE_LIMIT')
            self.assertFalse(r['proves_optimality'])
        data=two_tradeoffs()
        self.assertEqual(solve(data,limits=Limits(max_merge_candidates=1))['status'],'RESOURCE_LIMIT')
        r=solve_lazy(data,limits=Limits(max_merge_candidates=1))
        self.assertEqual(r['status'],'FEASIBLE_LIMIT')
        self.assertLessEqual(r['lower_bound'],10);self.assertGreaterEqual(r['upper_bound'],10)

    def test_immutable_input_and_integer_range(self):
        data=tradeoff_case(); prepared=prepare(data)
        data['instance']['b'][1]=1000
        self.assertEqual(prepared.solve(1)['objective'],4)
        self.assertEqual(solve(data)['objective'],1000)
        huge=10**80
        data=tradeoff_case()
        data['instance']['b']=[a*huge for a in data['instance']['b']]
        data['instance']['sources'][0]['coeff']=[a*huge for a in data['instance']['sources'][0]['coeff']]
        self.assertEqual(solve(data)['objective'],4*huge)
        self.assertEqual(solve_lazy(data)['objective'],4*huge)

    def test_invalid_inputs(self):
        for change in [('budget',True),('budget',-1),('budget',2)]:
            data=tradeoff_case();data['spec'][change[0]]=change[1]
            with self.assertRaises(ValueError):solve(data)
        data=tradeoff_case();data['instance']['sources'][0]['scope']=[0,0,2]
        with self.assertRaises(ValueError):solve(data)
        for kwargs in [dict(time_limit=-1),dict(time_limit=float('nan')),dict(max_events=0)]:
            with self.assertRaises(ValueError):Limits(**kwargs)

    def test_determinism_and_generic_enumerator(self):
        for seed in range(20):
            data=random_separable(3000+seed)
            a=solve(data);b=solve(data)
            self.assertEqual((a['objective'],a['x']),(b['objective'],b['x']))
            self.assertEqual(a['objective'],solve(data,fast=False)['objective'])

    def test_interior_events_and_hull(self):
        envelope=Envelope.build((-2,3),(4,1))
        v,s,events=envelope.events()
        self.assertIn((1,1),events)
        guard=Guard(Limits(time_limit=None))
        curve=Curve.build([envelope],guard)
        for gamma in [0,1]:
            direct=max((envelope.query(t)[0]-gamma*t,-t) for t in range(8))
            value,t=curve.query(gamma)
            self.assertEqual((value,-t),direct)


if __name__=='__main__':unittest.main()
