import unittest,random
from pces import prepare as prepare_auto,solve_many as solve_many_auto,solve as solve_auto,solve_conditioned,Limits
from tests.oracles import random_separable,brute_force,raw_value,coupled_case
from tests.design_cases import frontiers_case
class SessionTests(unittest.TestCase):
 def test_budget_order_and_reuse(self):
  for seed in range(120):
   p=random_separable(20261105+seed);G=len(set(p['spec']['source_groups']))
   try:s=prepare_auto(p)
   except Exception:
    self.assertIsNone(brute_force(p)[0]);continue
   for g in list(range(G+1))+list(reversed(range(G+1))):
    expected,_=brute_force(p,g);r=s.solve(g);self.assertEqual(r['objective'],expected)
    if expected is not None:self.assertEqual(raw_value(p,r['x'],g),expected)
 def test_deadline_and_validation(self):
  p=random_separable(3)
  self.assertEqual(solve_many_auto(p,[0],limits=Limits(time_limit=0))['status'],'RESOURCE_LIMIT')
  with self.assertRaises(ValueError):solve_many_auto(p,[-1])
 def test_conditioned_engines_and_partial(self):
  for seed in range(40):
   p=coupled_case(seed);v,_=brute_force(p)
   for engine in ['auto','profile','search']:
    r=solve_conditioned(p,engine=engine,cutset=[0]);self.assertEqual(r['objective'],v)
   r=solve_conditioned(p,cutset=[0],max_branches=1)
   if r['objective'] is not None:self.assertLessEqual(r['objective'],v)
   self.assertGreaterEqual(r['upper_bound'],v)
 def test_profile_probe_fallback(self):
  rng=random.Random(21);p=frontiers_case([[(rng.randrange(25),rng.randrange(25)) for _ in range(2)] for _ in range(14)])
  # Enumerate one-hot choices instead of all 28 binary coordinates.
  import itertools
  best=max(raw_value(p,[int(j==choice) for choice in bits for j in range(2)]) for bits in itertools.product(range(2),repeat=14))
  r=solve_auto(p);self.assertEqual(r['objective'],best)
  r=solve_auto(p,limits=Limits(max_merge_candidates=2),max_search_nodes=0)
  self.assertLessEqual(r['lower_bound'],best);self.assertGreaterEqual(r['upper_bound'],best)
