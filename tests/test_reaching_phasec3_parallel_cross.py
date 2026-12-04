"""Every source coordinate system has one worker across rolling folds."""
import unittest
from collections import Counter
from src.scripts.run_reaching_phasec3_parallel_cross import case_owner
from src.scripts.run_reaching_phasec3_cross import case_grid


class CrossSchedulingContracts(unittest.TestCase):
    def test_same_checkpoint_same_worker_and_balanced_families(self):
        counts=Counter();owners={}
        for fold,encoder,family,kind,seed in case_grid('common'):
            owner=case_owner(encoder,family,seed,2);key=(encoder,family,seed)
            self.assertEqual(owners.setdefault(key,owner),owner)
            counts[owner,encoder,family]+=1
        self.assertEqual(sum(v for k,v in counts.items() if k[0]==0),18)
        self.assertEqual(sum(v for k,v in counts.items() if k[0]==1),18)
        for owner in (0,1):
            for encoder in ('GRU','TCN'):
                for family in ('D','F'):
                    self.assertIn(counts[owner,encoder,family],(3,6))


if __name__=='__main__':
    unittest.main()
