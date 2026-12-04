import tempfile
import unittest
import pandas as pd
from sklearn.metrics import f1_score
from src.emotion_video_baselines.first_three_sessions_report import compute_metrics

class DailyPooling(unittest.TestCase):
    def test_daily_is_pooled_predictions_not_session_f1_average(self):
        p=pd.DataFrame(dict(model=['gru']*4,seed=[0]*4,trial_uid=['a','b','c','d'],group_id=['a','b','c','d'],
                            session_id=[1,2,2,2],date=['2026-10-26']*4,true_label=[0,0,1,2],predicted_label=[0,1,1,2]))
        with tempfile.TemporaryDirectory(prefix='emotion_first3_metrics_') as out:
            cfg={'output_root':out,'small_group_n':20,'bootstrap_seed':17,'bootstrap_replicates':20}
            overall,daily,sessions=compute_metrics(p,cfg)
            correct=f1_score(p.true_label,p.predicted_label,labels=[0,1,2],average='macro',zero_division=0)
            self.assertAlmostEqual(daily.macro_f1_mean.iloc[0],correct)
            self.assertNotAlmostEqual(daily.macro_f1_mean.iloc[0],sessions.macro_f1_mean.mean())
            self.assertEqual(daily.n.iloc[0],4)
            self.assertEqual(daily.session_ids.iloc[0],'1;2')

if __name__=='__main__':unittest.main()
