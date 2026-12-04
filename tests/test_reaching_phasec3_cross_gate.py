"""Context escalation uses validation variation, with complete seed/horizon cells."""
import unittest
import pandas as pd
from src.body.evaluation.reaching_phasec3_cross import context_gate


class CrossGateContracts(unittest.TestCase):
    def evidence(self):
        rows=[]
        for encoder,gains in [('GRU',[-.01,.07]),('TCN',[.002,.004])]:
            for fold in ('fold1','fold2','fold3'):
                for index,gain in enumerate(gains):
                    for seed in (0,1,2):
                        for horizon in (64,128,256,384):
                            for path in ('oracle','shared'):
                                rows.append(dict(encoder=encoder,adapter='common',fold_id=fold,session_id=f'{fold}_v{index}',
                                    seed=seed,horizon_ms=horizon,context_seconds=60,path=path,
                                    split='outer_validation_internal_test',mean_r2=.3+seed*.001+(gain if path=='oracle' else 0)))
        return pd.DataFrame(rows)

    def config(self):
        return {'phaseC3_cross':{'context_F_gate_mean_oracle_gain':.01,
            'context_F_gate_session_sd':.01,'context_F_gate_required_folds':2}}

    def test_gate_requires_gain_and_between_session_variation(self):
        result=context_gate(self.evidence(),self.config())
        self.assertEqual(result['eligible'],{'GRU':True,'TCN':False})
        self.assertFalse(result['outer_fold_test_used'])
        self.assertEqual(len(result['fold_details']),6)

    def test_reject_outer_test_and_incomplete_cells(self):
        rows=self.evidence();rows['split']='outer_fold_test_internal_test'
        with self.assertRaises(PermissionError):
            context_gate(rows,self.config())
        rows=self.evidence();rows=rows.drop(rows[rows.horizon_ms.eq(128)].index[0])
        with self.assertRaises(ValueError):
            context_gate(rows,self.config())

    def test_gate_is_specific_to_one_adapter_stage(self):
        rows=self.evidence();rows.loc[0,'adapter']='native'
        with self.assertRaises(ValueError):
            context_gate(rows,self.config())


if __name__=='__main__':
    unittest.main()
