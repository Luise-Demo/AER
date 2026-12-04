import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.scripts.indy_context_calibration.common import SOURCES, akeys, bkeys
from src.scripts.indy_context_calibration.data import checked_support,legal_grid,positions,slot_ms,slot_session

class CalibrationContract(unittest.TestCase):
    def test_matched_slots(self):
        for n in (1,6):
            pairs=[(slot_session(n,j),int(k)) for j in range(24) for k in slot_ms(j)]
            self.assertEqual(len(set(pairs)),4608)
            for s in SOURCES[:n]: self.assertEqual(sum(p[0]==s for p in pairs),4608//n)
        np.testing.assert_array_equal([slot_session(6,j) for j in range(6)],SOURCES)
        self.assertEqual(slot_session(6,6),SOURCES[1])

    def test_half_open_physical_contract(self):
        t=125.003+np.arange(0,301,.004);ms,ends=legal_grid(t,60000,t[0]+180)
        support,_=checked_support(t,ends,(t[0]+60,t[0]+180));self.assertTrue(np.all(support[:,1]<t[0]+180))
        self.assertEqual(ms[0],60440)
        with self.assertRaises(PermissionError): checked_support(t,ends[-1:],(t[0]+60,support[-1,1]))
        _,_,sp,ok=positions(t,np.array([ends[-1]+.02]));self.assertTrue(ok[0] and sp[0,1]>=t[0]+180)

    def test_manifest_cardinality(self):
        self.assertEqual(len(set(akeys())),9);self.assertEqual(len(set(bkeys())),48)
        self.assertEqual(sum('wrong' in k for k in bkeys()),2)

    def test_paired_estimands(self):
        from src.scripts.indy_context_calibration.analyze import contrasts,b
        primary=[v for v in contrasts() if v.primary]
        self.assertEqual(len(primary),5)
        interaction=primary[3]
        self.assertEqual(interaction.columns,[b(6,5),b(6,1),b(1,5),b(1,1)])
        self.assertEqual(interaction.weights,[1,-1,-1,1])
        for c in contrasts():
            valid=set(akeys()+['Moments_ref'] if c.part=='A' else bkeys())
            self.assertTrue(set(c.columns)<=valid)
            self.assertEqual(sum(c.weights),0)

    def test_scoring_guard_and_negative_scores(self):
        from src.scripts.indy_context_calibration import score
        with tempfile.TemporaryDirectory() as d, patch.object(score,'protocol',return_value='test'), patch.object(score,'truth_for') as read_truth:
            with self.assertRaises(PermissionError):
                score.score(Path(d))
            read_truth.assert_not_called()
        y=np.stack([np.arange(5.),np.arange(5.)],axis=1)
        self.assertLess(score.independent(y,-y)['r2_mean'],0)
        self.assertIsNone(score.independent(np.ones_like(y),y)['r2_mean'])
