import unittest
import numpy as np
import pandas as pd
from src.emotion_video_baselines.common import load_config
from src.emotion_video_baselines.first_three_sessions import make_assignment,DEFAULT_CONFIG

class FirstThreeSplit(unittest.TestCase):
    def test_real_timestamps_and_source_only_validation(self):
        cfg=load_config(DEFAULT_CONFIG);raw=pd.read_csv(cfg['data_root']+'/trials.csv')
        d,drop,order,checks=make_assignment(raw,cfg)
        self.assertEqual(checks['source_sessions'],[1,2,3]);self.assertEqual(checks['shared_source_test_dates'],['2026-10-26'])
        self.assertEqual(len(d.query("split=='source'")),163);self.assertEqual(len(d.query("split=='test'")),858)
        self.assertEqual(len(drop),0)
        self.assertEqual(set(d.query("internal_split=='val'").session_id),{1,2,3})
        self.assertTrue((d.query("split=='test'").internal_split=='not_used').all())
        self.assertTrue(checks['all_test_after_source_end'])
        # Change the metadata table ordering; group assignment and temporal ordering must be stable.
        shuffled=raw.sample(frac=1,random_state=13).reset_index(drop=True)
        d2,_,order2,_=make_assignment(shuffled,cfg)
        self.assertEqual(order.session_id.tolist(),order2.session_id.tolist())
        pd.testing.assert_series_equal(d.set_index('trial_uid').internal_split.sort_index(),d2.set_index('trial_uid').internal_split.sort_index())
    def test_cross_boundary_video_is_removed_only_from_source(self):
        cfg=load_config(DEFAULT_CONFIG);raw=pd.read_csv(cfg['data_root']+'/trials.csv')
        early=raw.index[(raw.session_id==1)&(raw.label==0)][0];late=raw.index[(raw.session_id==4)&(raw.label==0)][0]
        early_uid=raw.loc[early,'trial_uid'];late_uid=raw.loc[late,'trial_uid'];raw.loc[late,'video_id']=raw.loc[early,'video_id']
        d,drop,_,_=make_assignment(raw,cfg)
        self.assertIn(early_uid,set(drop.trial_uid));self.assertNotIn(early_uid,set(d.trial_uid));self.assertIn(late_uid,set(d.query("split=='test'").trial_uid))

if __name__=='__main__':unittest.main()
