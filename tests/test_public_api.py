"""Canonical PCES entry points and reusable reserved-compilation policy."""
import inspect
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import pces
from pces import automatic
from .oracles import brute_force, tradeoff_case, two_tradeoffs


class PublicAPITests(unittest.TestCase):
    def test_one_identity_and_integrated_defaults(self):
        payload = tradeoff_case()
        self.assertTrue(pces.__version__)
        self.assertTrue(inspect.signature(pces.solve).parameters['profile_fallback'].default)
        self.assertTrue(inspect.signature(pces.Session.solve).parameters['profile_fallback'].default)
        for function, mode in ((pces.solve, 'auto'), (pces.solve_profile, 'profile'),
                               (pces.solve_search, 'search'), (pces.solve_lazy, 'lazy'),
                               (pces.solve_conditioned, 'conditioned')):
            result = function(payload)
            self.assertEqual(result['method'], 'pces')
            self.assertEqual(result['solver_version'], pces.__version__)
            self.assertEqual(result['execution_mode'], mode)
            self.assertEqual(result['objective'], 4)
        self.assertTrue(pces.solve(payload)['reserved_compilation'])
        self.assertFalse(pces.solve(payload, profile_fallback=False)['reserved_compilation'])
        self.assertEqual(pces.compile_profile(payload).solve(1)['execution_mode'], 'profile')

    def test_batch_and_session_share_the_final_policy(self):
        payload = two_tradeoffs()
        budgets = [1, 0, 1]
        batch = pces.solve_many(payload, budgets)
        profile = pces.solve_many_profile(payload, budgets)
        session = pces.prepare(payload)
        self.assertIsInstance(session, pces.Session)
        self.assertEqual(batch['execution_mode'], 'batch')
        self.assertEqual(profile['execution_mode'], 'profile-batch')
        for budget, first, second in zip(budgets, batch['results'], profile['results']):
            reference, _ = brute_force(payload, budget)
            self.assertEqual(first['objective'], reference)
            self.assertEqual(second['objective'], reference)
            self.assertEqual(session.solve(budget)['objective'], reference)
            self.assertTrue(first['reserved_compilation'])

    def test_failed_probe_remains_available_at_a_different_budget(self):
        payload = two_tradeoffs()
        payload['spec']['source_groups'] = ['first', 'second']
        session = pces.prepare(payload, limits=pces.Limits(time_limit=5))
        session.estimate = 100_001
        original = automatic._prepare_model
        phases = []

        def compile_after_failed_probe(model, guard, *args, **kwargs):
            phases.append(guard.limits.max_profile_states)
            if guard.limits.max_profile_states == 50_000:
                raise pces.ResourceLimit('profile_storage_gate')
            return original(model, guard, *args, **kwargs)

        unfinished = dict(status='RESOURCE_LIMIT', reason='search_node_limit', x=None,
                          objective=None, lower_bound=None, upper_bound=100,
                          absolute_gap=None, proves_optimality=False, search_nodes=128)
        with patch.object(automatic, '_prepare_model', side_effect=compile_after_failed_probe), \
                patch.object(automatic, 'search_local', side_effect=lambda *a, **k: dict(unfinished)):
            first = session.solve(1, profile_fallback=False)
            self.assertFalse(first['proves_optimality'])
            self.assertEqual(session.probe_failure, 'profile_storage_gate')
            second = session.solve(2)
        self.assertEqual(second['strategy'], 'reserved_profile')
        self.assertEqual(second['objective'], brute_force(payload, 2)[0])
        self.assertEqual(phases, [50_000, 2_000_000])
        self.assertNotIn('probe', [stage['phase'] for stage in second['routing_stages']])
        self.assertIn('full_profile', [stage['phase'] for stage in second['routing_stages']])
        self.assertEqual(pces.audit(session.model, second['x'], 2), second['objective'])

    def test_explicit_search_does_not_inherit_a_profile_switch(self):
        payload = two_tradeoffs()
        session = pces.prepare(payload, limits=pces.Limits(time_limit=5))
        session.estimate = 100_001
        session.probe_attempted = True
        session.probe_failure = 'profile_storage_gate'
        with patch.object(automatic, '_prepare_model') as compile_profile:
            result = session.solve(strategy='search', max_search_nodes=0)
        compile_profile.assert_not_called()
        self.assertEqual(result['strategy'], 'search')
        self.assertLessEqual(result['lower_bound'], brute_force(payload)[0])
        self.assertGreaterEqual(result['upper_bound'], brute_force(payload)[0])

    def test_cli_uses_one_default_solver(self):
        root = Path(__file__).resolve().parents[1]
        command = [sys.executable, '-B', '-S', '-m', 'pces', 'examples/tradeoff.json']
        completed = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
        result = json.loads(completed.stdout)
        self.assertEqual((result['method'], result['solver_version'], result['objective']),
                         ('pces', pces.__version__, 4))
        self.assertTrue(result['reserved_compilation'])
        disabled = subprocess.run(command+['--no-profile-fallback'], cwd=root,
                                  capture_output=True, text=True, check=True)
        self.assertFalse(json.loads(disabled.stdout)['reserved_compilation'])


if __name__ == '__main__':
    unittest.main()
