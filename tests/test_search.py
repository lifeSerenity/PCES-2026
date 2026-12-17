import copy,random,unittest
from fractions import Fraction
from pces import solve_profile as solve,solve as solve_auto,solve_search,Limits,validate_and_freeze,audit
from pces.search import concave_upper
from .oracles import random_separable,brute_force,raw_value,two_tradeoffs
from .design_cases import quadratic_output,irregular_merge,repeated_tradeoff


def mix(a,b):
    a=copy.deepcopy(a);b=copy.deepcopy(b);n=a['instance']['n']
    a['instance']['n']+=b['instance']['n'];a['instance']['b']+=b['instance']['b']
    for kind in ['sources','constraints']:
        for r in b['instance'][kind]:r['scope']=[v+n for v in r['scope']];r['name']='mix_'+r['name']
        a['instance'][kind]+=b['instance'][kind]
    a['spec']['source_groups']+=['mix_'+g for g in b['spec']['source_groups']]
    a['spec']['budget']+=b['spec']['budget'];return a


class SearchTests(unittest.TestCase):
    def test_rational_bound_against_intersections(self):
        for seed in range(200):
            rng=random.Random(seed);D=8
            coeff=[list(zip([0,2,4,6,8],[rng.randrange(-60,70) for _ in range(5)])) for _ in range(rng.randint(1,6))]
            gamma=rng.randrange(len(coeff)+1);points={Fraction(0)}
            for lines in coeff:
                for k,b in lines:
                    for j,c in lines:
                        if k!=j:
                            x=Fraction(b-c,k-j)
                            if x>=0:points.add(x)
            expected=max(sum(min(b+(D-k)*t for k,b in lines) for lines in coeff)-D*gamma*t for t in points)
            self.assertEqual(concave_upper(coeff,D,gamma)[0],expected,seed)

    def test_signed_search_and_partial_certificates(self):
        for seed in range(500):
            data=random_separable(20371104+seed);expected,_=brute_force(data)
            for fn in [solve_auto,solve_search]:
                r=fn(data);self.assertEqual(r['status'],'infeasible' if expected is None else 'optimal',(seed,r))
                self.assertEqual(r['objective'],expected)
                if expected is not None:self.assertEqual(raw_value(data,r['x']),expected)
            if expected is not None:
                for cap in [0,1,3]:
                    r=solve_search(data,max_search_nodes=cap)
                    self.assertLessEqual(r['lower_bound'],expected);self.assertGreaterEqual(r['upper_bound'],expected)
                    self.assertEqual(raw_value(data,r['x']),r['objective'])

    def test_large_output_without_merge(self):
        r=solve_auto(quadratic_output(1500))
        self.assertEqual((r['status'],r['objective'],r['merged_profile_states']),('optimal',1124999,0))
        self.assertEqual(r['search_nodes'],0)

    def test_nontrivial_search_and_limit(self):
        data=irregular_merge(1500);a=solve_auto(data);b=solve_search(data,max_search_nodes=0)
        self.assertEqual(a['status'],'optimal');self.assertGreater(a['search_nodes'],0);self.assertGreater(a['root_gap'],0)
        self.assertEqual(b['status'],'FEASIBLE_LIMIT');self.assertLessEqual(b['lower_bound'],a['objective'])
        self.assertGreaterEqual(b['upper_bound'],a['objective'])

    def test_hybrid_many_easy_groups(self):
        r=solve_auto(mix(quadratic_output(100),repeated_tradeoff(128)))
        self.assertEqual((r['status'],r['objective']),('optimal',5511))
        self.assertEqual((r['exact_groups'],r['searched_groups'],r['search_nodes']),(128,1,0))

    def test_hybrid_all_budgets(self):
        data=mix(irregular_merge(70,5),repeated_tradeoff(3))
        for gamma in range(5):
            a=solve_auto(data,budget=gamma);b=solve(data,budget=gamma)
            self.assertEqual(a['status'],'optimal',a);self.assertEqual(a['objective'],b['objective'])
            self.assertEqual(audit(validate_and_freeze(data),a['x'],gamma),a['objective'])

    def test_limits_and_invalid(self):
        for kw in [dict(max_search_nodes=-1),dict(max_search_nodes=True),dict(strategy='bad')]:
            with self.assertRaises(ValueError):solve_auto(two_tradeoffs(),**kw)
        self.assertEqual(solve_auto(two_tradeoffs(),limits=Limits(time_limit=0))['status'],'RESOURCE_LIMIT')
        data=irregular_merge(70);r=solve_search(data,limits=Limits(max_profile_states=200));expected=solve_search(data)['objective']
        self.assertEqual(r['status'],'FEASIBLE_LIMIT');self.assertLessEqual(r['lower_bound'],expected);self.assertGreaterEqual(r['upper_bound'],expected)
