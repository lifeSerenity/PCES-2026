"""Zero-budget regression tests. Check both objective and route."""
import unittest
from unittest.mock import patch

import pces
from pces import automatic
from pces.search import robust_value
from tests.design_cases import frontiers_case
from tests.oracles import brute_force, raw_value, random_separable, tradeoff_case


class ZeroBudget(unittest.TestCase):
    def test_threshold_supports_fixed_assignment(self):
        for loads in ([], [0], [-8, -1], [10, -2, 1], [10**32, 3], [4, 4]):
            value, t = robust_value(7, -4, loads, 0)
            self.assertEqual(value, 3 + sum(loads))
            self.assertEqual(t, max([0] + loads))
            self.assertEqual(value, 3 + sum(min(q, t) for q in loads))

    def test_virtual_threshold_may_be_too_small(self):
        # (p,q)=(1,0),(0,2) has virtual load 1, nominal witness load 2.
        m = frontiers_case([[(1, 1), (0, 2)]])
        s = pces.prepare(m)
        with patch.object(automatic, "_prepare_model", side_effect=AssertionError("unnecessary compilation")):
            r = s.solve(0)
        self.assertEqual((r["objective"], r["threshold"]), (2, 2))
        self.assertEqual(r["x"], [0, 1])
        self.assertEqual(r["strategy"], "closed_form_certificate")
        self.assertIsNone(s.prepared)
        self.assertFalse(s.probe_attempted)

    def test_degenerate_virtual_load(self):
        # V=P=10 here, so taking the virtual load as t would select the wrong state.
        m = tradeoff_case()
        r = pces.solve(m, budget=0, limits=pces.Limits(max_events=1))
        self.assertEqual((r["lower_bound"], r["upper_bound"]), (10, 10))
        self.assertEqual((r["threshold"], r["x"]), (10, [1, 0, 0]))

    def test_random_zero_with_offsets_and_free_components(self):
        checked = 0
        for seed in range(160):
            m = random_separable(seed)
            best, _ = brute_force(m, 0)
            if best is None:
                continue
            s = pces.prepare(m)
            r = s.solve(0)
            self.assertEqual(r["strategy"], "closed_form_certificate")
            self.assertEqual(r["objective"], best)
            self.assertEqual(raw_value(m, r["x"], 0), best)
            self.assertEqual((r["lower_bound"], r["upper_bound"]), (best, best))
            self.assertIsNone(s.prepared)
            checked += 1
        self.assertGreater(checked, 120)

    def test_shared_and_independent_queries(self):
        m = tradeoff_case()
        budgets = [0, 0, 1, 0]
        runs = pces.solve_many(m, budgets)["results"]
        self.assertEqual([r["objective"] for r in runs], [10, 10, 4, 10])
        self.assertEqual([r["strategy"] for r in runs],
                         ["closed_form_certificate", "closed_form_certificate", "profile", "cached_profile"])
        for g, result in zip(budgets, runs):
            self.assertEqual(result["objective"], pces.solve(m, budget=g)["objective"])
