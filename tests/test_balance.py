import random,unittest
from pces import solve_search,audit,validate_and_freeze
from .design_cases import frontiers_case
from .oracles import brute_force


class BalanceTests(unittest.TestCase):
    def test_signed_offsets_against_exhaustive_choices(self):
        for seed in range(150):
            rng=random.Random(seed);n=rng.randint(2,12)
            weights=[rng.randint(1,10000) for _ in range(n)]
            data=frontiers_case([[(w,0),(0,w)] for w in weights])
            data['instance']['base_offset']=rng.randint(-20,20)
            delta=rng.randint(-sum(weights),sum(weights))
            data['instance']['sources'][0]['offset']=delta
            target=max(data['instance']['base_offset']+min(s,sum(weights)+delta-s)
                       for mask in range(1<<n) for s in [sum(w for i,w in enumerate(weights) if mask>>i&1)])
            a=solve_search(data);b=solve_search(data,mitm=False)
            self.assertEqual(a['status'],'optimal');self.assertEqual(a['objective'],target);self.assertEqual(b['objective'],target)
            m=validate_and_freeze(data);self.assertEqual(audit(m,a['x'],1),target)

    def test_difficult_partition_closes(self):
        rng=random.Random(20261105);weights=[rng.randint(1000000,100000000) for _ in range(36)]
        data=frontiers_case([[(w,0),(0,w)] for w in weights])
        a=solve_search(data)
        self.assertEqual((a['status'],a['objective']),('optimal',sum(weights)//2))
        self.assertEqual(a['mitm_half_states'],1<<18);self.assertTrue(a['mitm_complete'])
