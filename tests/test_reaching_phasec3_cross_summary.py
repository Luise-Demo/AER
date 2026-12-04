"""Context repetitions and seeds are averaged within sessions before inference."""
import unittest
import pandas as pd
from src.scripts.summarize_reaching_phasec3_cross import aggregate_sessions,statistics


class CrossSummaryContracts(unittest.TestCase):
    def observations(self):
        return pd.DataFrame([dict(fold_id='fold1',session_id='indy_20160915_01',encoder='GRU',
            family='F',adapter='common',context_seconds=60,path='shared',horizon_ms=128,
            seed=seed,context_style=style,context_repeat=repeat,mean_r2=seed+.1*index,rmse_mm_s=10.)
            for seed in (0,1,2) for index,(style,repeat) in enumerate(
                [('first',0),('random',0),('random',1),('random',2)])])

    def test_equal_context_then_seed_weight(self):
        result=aggregate_sessions(self.observations())
        self.assertEqual(len(result),1);self.assertAlmostEqual(result.mean_r2.iloc[0],1.15)

    def test_reject_missing_duplicate_and_unplanned_seed(self):
        rows=self.observations()
        for invalid in (rows.iloc[1:],pd.concat([rows,rows.iloc[:1]]),rows.assign(seed=rows.seed.replace({2:99}))):
            with self.assertRaises(ValueError):
                aggregate_sessions(invalid)

    def test_context_inference_is_conditional_and_has_matched_direct_control(self):
        sessions={'indy_20160411_02','indy_20160418_01','indy_20160426_01'};rows=[]
        for session in sorted(sessions):
            for encoder in ('GRU','TCN'):
                for h in (128,256):
                    values=[('F','identity',.2),('F','source',.25),('F','shared',.3),('D','shared',.31)]
                    if encoder=='GRU':
                        values += [('F','context',.32),('D','context',.32)]
                    for family,path,value in values:
                        rows.append(dict(fold_id='fold1',session_id=session,encoder=encoder,family=family,
                            path=path,mean_r2=value,adapter='common',context_seconds=60,horizon_ms=h))
        result=statistics(pd.DataFrame(rows),'common',60,sessions)
        self.assertEqual(result['conditional_context_eligible_encoders'],['GRU'])
        contrasts=result['contrasts']['conditional_Context_increment_F_vs_Direct']
        self.assertEqual(len(contrasts),2)
        self.assertAlmostEqual(contrasts[0]['mean_delta'],.01)
        self.assertTrue(all(row['validation_gate_conditional'] for row in contrasts))


if __name__=='__main__':
    unittest.main()
