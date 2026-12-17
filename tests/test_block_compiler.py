"""Differential checks for exact-one block compilation and original witnesses."""
import json
import random
import unittest

from pces import Limits, audit, solve_profile as solve, solve as solve_auto, validate_and_freeze
from pces.compiler import (Component, Guard, Infeasible, LocalCache,
                                    ResourceLimit, compile_locals, local_options)
from .oracles import brute_force


def block_payload(seed, blocks=3, uncovered=1):
    rng = random.Random(seed)
    n = 2 * blocks + uncovered
    witness = [0] * n
    constraints = []
    for j in range(blocks):
        a = 2 * j
        witness[a + rng.randrange(2)] = 1
        constraints.append(dict(name=f'choose{j}', scope=[a, a+1], coeff=[1, 1], lb=1, ub=1))
    for j in range(2*blocks, n):
        witness[j] = rng.randrange(2)
    # Signed residual rows connect the component and exercise both bounds.
    for j in range(3):
        coefficients = [rng.choice([-4, -2, -1, 1, 3]) for _ in range(n)]
        value = sum(a*x for a, x in zip(coefficients, witness))
        constraints.append(dict(name=f'row{j}', scope=list(range(n)), coeff=coefficients,
                                lb=value-rng.randrange(4), ub=value+rng.randrange(4)))
    return dict(instance=dict(n=n, b=[rng.randint(-8, 8) for _ in range(n)],
                             constraints=constraints, base_offset=-3,
                             sources=[dict(name='source', scope=list(range(n)),
                                           coeff=[rng.randint(-9, 9) for _ in range(n)], offset=-2)]),
                spec=dict(source_groups=['g'], budget=1))


def options(payload, fast, prune=True, limits=None, cache=None):
    model = validate_and_freeze(payload)
    component = Component(tuple(range(model.n)), model.constraints, 0)
    return local_options(model, component, dict(model.rows[0]),
                         Guard(limits or Limits(time_limit=None)), prune, fast, cache)


class BlockCompilerTests(unittest.TestCase):
    def test_differential_profiles_signed_rows_and_uncovered_variables(self):
        for seed in range(120):
            payload = block_payload(seed, blocks=2+seed % 3, uncovered=seed % 3)
            for prune in (False, True):
                with self.subTest(seed=seed, prune=prune):
                    a, b = options(payload, True, prune), options(payload, False, prune)
                    self.assertEqual((a.q, a.p, a.masks), (b.q, b.p, b.masks))
                    self.assertEqual(a.raw_states, b.raw_states)
                    self.assertGreater(a.exact_one_blocks, 0)
                    self.assertLess(a.reduced_candidates, a.binary_candidates)
                    self.assertLessEqual(a.feasible_leaves, a.reduced_candidates)

    def test_original_optima_and_recovered_decisions(self):
        for seed in range(36):
            payload = block_payload(1000+seed, blocks=2+seed % 3, uncovered=seed % 2)
            model = validate_and_freeze(payload)
            for budget in (0, 1):
                expected, _ = brute_force(payload, budget)
                for fn in (solve, solve_auto):
                    result = fn(model, budget=budget)
                    self.assertTrue(result['proves_optimality'], result)
                    self.assertEqual(result['objective'], expected)
                    self.assertEqual(audit(model, result['x'], budget), expected)

    def test_overlapping_exact_one_rows_remain_residual(self):
        payload = block_payload(7, blocks=3, uncovered=2)
        payload['instance']['constraints'] = [
            dict(name='first', scope=[0, 1, 2], coeff=[1, 1, 1], lb=1, ub=1),
            dict(name='overlap', scope=[1, 2, 3], coeff=[1, 1, 1], lb=1, ub=1),
            dict(name='last', scope=[4, 5], coeff=[1, 1], lb=1, ub=1),
            dict(name='signed', scope=list(range(8)), coeff=[2, -3, 1, -1, 4, -2, 1, -4], lb=-3, ub=3)]
        a, b = options(payload, True, False), options(payload, False, False)
        self.assertEqual((a.q, a.p, a.masks), (b.q, b.p, b.masks))
        self.assertEqual(a.exact_one_blocks, 2)
        self.assertGreater(a.pruned_nodes, 0)

    def test_infeasible_residual_never_yields_partial_profile(self):
        payload = block_payload(2, blocks=2, uncovered=0)
        payload['instance']['constraints'] = payload['instance']['constraints'][:2] + [
            dict(name='contradiction', scope=[0, 1, 2, 3], coeff=[1, 1, 1, 1], lb=3, ub=3)]
        for fast in (False, True):
            with self.assertRaises(Infeasible):
                options(payload, fast)
        self.assertEqual(solve(payload)['status'], 'infeasible')

    def test_equal_scores_keep_smallest_original_mask(self):
        payload = block_payload(0, blocks=3, uncovered=1)
        payload['instance']['b'] = [0] * 7
        payload['instance']['sources'][0]['coeff'] = [0] * 7
        payload['instance']['constraints'] = payload['instance']['constraints'][:3]
        a, b = options(payload, True), options(payload, False)
        self.assertEqual((a.q, a.p, a.masks), (b.q, b.p, b.masks))
        self.assertEqual(a.masks, (1+4+16,))

    def test_reduced_product_crosses_old_state_gate(self):
        payload = block_payload(4, blocks=6, uncovered=0)
        limits = Limits(time_limit=None, max_component_states=64)
        a = options(payload, True, limits=limits)
        self.assertEqual((a.candidates, a.binary_candidates, a.reduced_candidates), (4096, 4096, 64))
        with self.assertRaisesRegex(ResourceLimit, 'component_state_gate'):
            options(payload, False, limits=limits)
        with self.assertRaisesRegex(ResourceLimit, 'component_state_gate'):
            options(payload, True, limits=Limits(time_limit=None, max_component_states=63))

    def test_resource_gates_return_no_false_certificate(self):
        payload = block_payload(21, blocks=4, uncovered=1)
        settings = [(Limits(time_limit=0), 'time_limit'),
                    (Limits(time_limit=None, max_component_nodes=1), 'component_node_gate'),
                    (Limits(time_limit=None, max_profile_states=1), 'profile_storage_gate')]
        for limits, reason in settings:
            with self.subTest(reason=reason):
                result = solve(payload, limits=limits)
                self.assertEqual(result['status'], 'RESOURCE_LIMIT')
                self.assertEqual(result['reason'], reason)
                self.assertFalse(result['proves_optimality'])
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                Limits(max_component_nodes=bad)

    def test_cache_and_aggregate_counter_meaning(self):
        payload = block_payload(39, blocks=4, uncovered=1)
        cache = LocalCache()
        a = options(payload, True, cache=cache)
        b = options(payload, True, cache=cache)
        self.assertIs(a, b)
        self.assertEqual(cache.hits, 1)
        model = validate_and_freeze(payload)
        local = compile_locals(model, Guard(Limits(time_limit=None)))
        self.assertEqual(local.stats['candidate_assignments'], 1 << model.n)
        self.assertEqual(local.stats['binary_assignment_space'], 1 << model.n)
        self.assertEqual(local.stats['reduced_candidate_assignments'], 1 << 5)
        self.assertEqual(local.stats['block_compiled_components'], 1)
        self.assertEqual(local.stats['exactly_one_blocks'], 4)
        self.assertEqual(local.stats['local_enumeration_nodes'], a.enumeration_nodes)

    def test_large_onehot_and_fixed_blocks_serialize_without_huge_counters(self):
        count = 15_000
        payload = dict(instance=dict(n=count, b=[0]*count, base_offset=0,
                                    sources=[dict(name='source', scope=list(range(count)),
                                                  coeff=[1]*count, offset=0)],
                                    constraints=[dict(name='choose', scope=list(range(count)),
                                                      coeff=[1]*count, lb=1, ub=1)]),
                       spec=dict(source_groups=['g'], budget=1))
        model = validate_and_freeze(payload)
        result = solve_auto(model, limits=Limits(time_limit=None))
        self.assertTrue(result['proves_optimality'])
        self.assertEqual(audit(model, result['x'], 1), 0)
        stats = result['local_statistics']
        self.assertIsNone(stats['binary_assignment_space'])
        self.assertEqual(stats['candidate_assignments'], count)
        self.assertEqual(stats['reduced_candidate_assignments'], count)
        self.assertEqual(json.loads(json.dumps(result))['objective'], 0)

        # A deliberately combined component of many fixed singleton blocks has
        # one assignment, although its historical binary count is oversized.
        count = 4100
        payload['instance'].update(n=count, b=[0]*count,
                                  sources=[dict(name='source', scope=list(range(count)),
                                                coeff=[0]*count, offset=0)],
                                  constraints=[dict(name=f'fixed{i}', scope=[i], coeff=[1], lb=1, ub=1)
                                               for i in range(count)])
        opt = options(payload, True)
        self.assertIsNone(opt.candidates)
        self.assertIsNone(opt.binary_candidates)
        self.assertEqual(opt.reduced_candidates, 1)
        self.assertEqual(opt.feasible_leaves, 1)
        self.assertEqual(opt.masks[0].bit_count(), count)


if __name__ == '__main__':
    unittest.main()
