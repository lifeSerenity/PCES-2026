import random
import unittest
from pces import solve_profile as solve,solve_lazy,solve_conditioned,Limits,solve_many_profile as solve_many
from pces.compiler import Guard,prune_entries
from pces.pareto import merge_profiles
from pces.envelope import Envelope,Curve,EventAccumulator
from .design_cases import (regular_merge,irregular_merge,quadratic_output,repeated_tradeoff,
                           redundant_constraint,source_free_hub,inconsistent_rows)
from .oracles import brute_force,two_tradeoffs


class DesignTests(unittest.TestCase):
    def test_merge_against_cartesian_and_witnesses(self):
        for seed in range(500):
            rng=random.Random(seed);profiles=[]
            for _ in range(2):
                entries={}
                for i in range(rng.randint(2,70)):
                    q,p=rng.randint(-300,300),rng.randint(-100,100)
                    if q not in entries or p>entries[q][0]:entries[q]=(p,i)
                profiles.append(prune_entries(entries))
            a,b=profiles
            left=[(q,v[0],i) for i,(q,v) in enumerate(a)]
            q=tuple(q for q,v in b);p=tuple(v[0] for q,v in b)
            result,stats=merge_profiles(left,q,p,Guard(Limits(time_limit=None)))
            candidates={}
            for q1,p1,node in left:
                for q2,p2 in zip(q,p):
                    total=q1+q2;score=p1+p2
                    if total not in candidates or score>candidates[total][0]:candidates[total]=(score,)
            expected=prune_entries(candidates)
            self.assertEqual([(q,v[0]) for q,v in result],[(q,v[0]) for q,v in expected],seed)
            for total,(score,node,j) in result:
                self.assertEqual((total,score),(left[node][0]+q[j],left[node][1]+p[j]))
            self.assertLessEqual(stats['evaluated'],stats['possible'])

    def test_regular_merge_crosses_old_gate(self):
        r=solve(regular_merge())
        self.assertEqual((r['status'],r['objective'],r['profile_states']),('optimal',1499,2999))
        self.assertEqual(r['pair_candidates'],4499)
        self.assertEqual(r['potential_pairs'],2251500)
        self.assertEqual(r['merge_statistics'][-1]['algorithm'],'concave_grid')

    def test_irregular_and_quadratic_frontiers(self):
        for data in [irregular_merge(50),quadratic_output(50)]:
            a=solve(data);b=solve(data,prune=False)
            self.assertEqual(a['objective'],b['objective'])
            self.assertEqual(a['merge_statistics'][-1]['algorithm'],'heap_skyline')
        r=solve(quadratic_output(50))
        self.assertEqual(r['profile_states'],2500)
        limited=solve_lazy(quadratic_output(50),limits=Limits(max_merge_candidates=100))
        self.assertEqual(limited['status'],'FEASIBLE_LIMIT')
        self.assertLessEqual(limited['lower_bound'],r['objective'])
        self.assertGreaterEqual(limited['upper_bound'],r['objective'])

    def test_event_replacements_match_rebuild(self):
        rng=random.Random(991);guard=Guard(Limits(time_limit=None))
        def random_envelope():
            q=sorted(rng.sample(range(-30,60),rng.randint(1,12)))
            return Envelope.build(q,[rng.randint(-50,50) for _ in q])
        envelopes=[random_envelope() for _ in range(15)]
        accumulator=EventAccumulator(envelopes,guard)
        for step in range(100):
            gid=rng.randrange(len(envelopes));envelopes[gid]=random_envelope()
            accumulator.replace(gid,envelopes[gid])
            a=accumulator.snapshot();b=Curve.build(envelopes,guard)
            self.assertEqual(a,b)
            for gamma in range(16):self.assertEqual(a.query(gamma),b.query(gamma))

    def test_lazy_schedule_and_single_final_audit(self):
        data=repeated_tradeoff(512)
        a=solve_lazy(data);b=solve_lazy(data,adaptive_batch=False)
        for r in [a,b]:
            self.assertEqual((r['status'],r['objective'],r['audit_calls']),('optimal',2048,1))
            self.assertEqual(r['event_builds'],1024)
        self.assertLessEqual(a['refinement_rounds'],7)
        self.assertEqual(b['refinement_rounds'],64)
        partial=solve_lazy(data,max_refinements=3)
        self.assertEqual((partial['status'],partial['refined_groups'],partial['audit_calls']),('FEASIBLE_LIMIT',3,1))
        self.assertLessEqual(partial['lower_bound'],2048)
        self.assertGreaterEqual(partial['upper_bound'],2048)

    def test_nonempty_infeasibility_and_tautology(self):
        for seed in range(30):
            data=inconsistent_rows(seed)
            self.assertIsNone(brute_force(data)[0])
            for fn in [solve,solve_lazy,solve_conditioned]:self.assertEqual(fn(data)['status'],'infeasible')
        for fn in [solve,solve_lazy]:
            r=fn(redundant_constraint());self.assertEqual((r['status'],r['objective']),('optimal',21))

    def test_source_free_articulation(self):
        r=solve_conditioned(source_free_hub(),max_cutset=1)
        self.assertEqual((r['status'],r['objective'],r['cutset']),('optimal',300,[200]))
        self.assertEqual(r['visited_branches'],2)

    def test_partial_limits_preserve_certificates(self):
        data=two_tradeoffs();expected=brute_force(data)[0]
        for limits in [Limits(max_merge_candidates=2),Limits(max_events=2),Limits(max_profile_states=30)]:
            r=solve_lazy(data,limits=limits)
            if r['objective'] is not None:
                self.assertLessEqual(r['lower_bound'],expected)
                self.assertGreaterEqual(r['upper_bound'],expected)
                self.assertEqual(r['audit_calls'],1)
            if r['proves_optimality']:self.assertEqual(r['objective'],expected)
        with self.assertRaises(ValueError):solve_many(data,[0],value_only=1)
