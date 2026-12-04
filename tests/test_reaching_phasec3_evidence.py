"""Factual summaries preserve paired sessions and require every planned seed."""
import unittest
import json
import pandas as pd
from src.scripts.summarize_reaching_phasec3_evidence import summarize


class EvidenceContracts(unittest.TestCase):
    def observations(self):
        sessions=['indy_20160411_02','indy_20160418_01','indy_20160426_01']
        rows=pd.DataFrame([dict(session_id=session,seed=seed,encoder=encoder,horizon_ms=128,
            value=index+seed*.01+(.05 if encoder=='TCN' else 0)) for index,session in enumerate(sessions)
            for seed in (0,1,2) for encoder in ('GRU','TCN')])
        return sessions,rows

    def test_paired_difference_and_seed_means(self):
        sessions,rows=self.observations();summary,contrasts=summarize(rows,['horizon_ms'],['value'],sessions)
        self.assertEqual(len(summary),2);self.assertEqual(len(contrasts),1)
        self.assertEqual(contrasts[0]['n_sessions'],3)
        self.assertAlmostEqual(contrasts[0]['mean_delta'],.05)
        self.assertAlmostEqual(summary[0]['mean'],1.01)
        json.dumps(contrasts,allow_nan=False)

    def test_incomplete_seed_and_session_rejected(self):
        sessions,rows=self.observations()
        for invalid in (rows.iloc[1:],rows[rows.session_id.ne(sessions[-1])]):
            with self.assertRaises(ValueError):
                summarize(invalid,['horizon_ms'],['value'],sessions)


if __name__=='__main__':
    unittest.main()
