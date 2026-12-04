"""Meaningful contract tests; independent of the scientific result."""
import unittest
import numpy as np
import pandas as pd
from src.emotion_video_baselines.common import load_config
from src.emotion_video_baselines.data import connect_groups,purge,check_split,band_features
from src.emotion_video_baselines.train import scores

class Contract(unittest.TestCase):
    def test_transitive_connection(self):
        d=pd.DataFrame(dict(trial_uid=['a','b','c','d'],video_id=['v1','v1','v2','v3'],session_id=[1,2,2,3],trial_id=[1,4,4,1],label=[0,0,0,1]))
        x=connect_groups(d)
        self.assertEqual(x.group_id.nunique(),2)
        self.assertEqual(x.group_id.iloc[0],x.group_id.iloc[2])
        self.assertNotEqual(x.group_id.iloc[0],x.group_id.iloc[3])
    def test_forward_purge_no_future_backfill(self):
        d=pd.DataFrame(dict(group_id=['x','x','x','y'],split=['source','val','future','source'],trial_uid=['a','b','c','d']))
        kept,dropped=purge(d,{'source':0,'val':1,'future':2})
        self.assertEqual(kept.trial_uid.tolist(),['c','d']);self.assertEqual(dropped.trial_uid.tolist(),['a','b'])
    def test_leak_fails(self):
        d=pd.DataFrame(dict(trial_uid=['a','b'],group_id=['x','x'],video_id=['v','v'],logical_trial_id=['1:1','1:1'],split=['train','val'],label=[0,0]))
        with self.assertRaisesRegex(ValueError,'LEAKAGE'):check_split(d,'A')
    def test_welch_alpha_and_scale(self):
        t=np.arange(2000)/200;x=np.tile(np.sin(2*np.pi*10*t),(59,1));cfg=load_config()
        log,power=band_features(x,cfg);self.assertEqual(log.shape,(295,))
        self.assertTrue(np.all(power.argmax(1)==2));self.assertAlmostEqual(power[0,2],.5,places=8)
        _,p2=band_features(2*x,cfg);np.testing.assert_allclose(p2,4*power,atol=1e-10)
    def test_metric_fixed_labels(self):
        s=scores(np.array([0,0,1,2]),np.array([0,1,1,2]));self.assertAlmostEqual(s['accuracy'],.75)
        self.assertAlmostEqual(s['macro_f1'],(2/3+2/3+1)/3)
        s=scores(np.array([0,0]),np.array([0,0]));self.assertAlmostEqual(s['macro_f1'],1/3);self.assertEqual(s['missing_classes'],'1;2')

if __name__=='__main__':unittest.main()
