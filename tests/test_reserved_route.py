import unittest
from unittest.mock import patch

from pces import Limits, ResourceLimit, audit, prepare as prepare_auto, solve_profile as solve
from pces import automatic
from .oracles import brute_force, two_tradeoffs


class ReservedRouteTests(unittest.TestCase):
    def setUp(self):
        self.payload = two_tradeoffs()
        self.optimum, _ = brute_force(self.payload)
        self.session = prepare_auto(self.payload, limits=Limits(time_limit=5))
        self.session.estimate = 100_001
        self.open = dict(status="RESOURCE_LIMIT", reason="search_node_limit", x=None,
                         objective=None, lower_bound=None, upper_bound=self.optimum+2,
                         absolute_gap=None, proves_optimality=False, search_nodes=128)

    def test_completed_profile_after_storage_gate(self):
        original = automatic._prepare_model

        def compile_with_failed_probe(model, guard, *args, **kwargs):
            if guard.limits.max_profile_states == 50_000:
                raise ResourceLimit("profile_storage_gate")
            return original(model, guard, *args, **kwargs)

        with patch.object(automatic, "_prepare_model", side_effect=compile_with_failed_probe), \
                patch.object(automatic, "search_local", return_value=dict(self.open)):
            result = self.session.solve(profile_fallback=True)
        self.assertEqual(result["strategy"], "reserved_profile")
        self.assertTrue(result["proves_optimality"])
        self.assertEqual(result["objective"], self.optimum)
        self.assertEqual(audit(self.session.model, result["x"], 1), self.optimum)

    def test_interrupted_profile_retains_audited_bounds(self):
        stops = [ResourceLimit("profile_storage_gate"), ResourceLimit("time_limit")]
        with patch.object(automatic, "_prepare_model", side_effect=stops), \
                patch.object(automatic, "search_local", return_value=dict(self.open)):
            result = self.session.solve(profile_fallback=True)
        self.assertEqual(result["reason"], "time_limit")
        self.assertEqual(result["status"], "FEASIBLE_LIMIT")
        self.assertEqual(audit(self.session.model, result["x"], 1), result["lower_bound"])
        self.assertLessEqual(result["lower_bound"], self.optimum)
        self.assertGreaterEqual(result["upper_bound"], self.optimum)
        self.assertLessEqual(result["upper_bound"], self.open["upper_bound"])

    def test_non_time_failure_can_restart(self):
        exact = dict(solve(self.payload), search_nodes=5)
        stops = [ResourceLimit("profile_storage_gate"), ResourceLimit("profile_storage_gate")]
        with patch.object(automatic, "_prepare_model", side_effect=stops), \
                patch.object(automatic, "search_local", side_effect=[dict(self.open), exact]):
            result = self.session.solve(profile_fallback=True)
        self.assertEqual(result["strategy"], "reserved_profile_then_search")
        self.assertEqual(result["search_nodes"], 133)
        self.assertEqual((result["lower_bound"], result["upper_bound"]), (self.optimum, self.optimum))
