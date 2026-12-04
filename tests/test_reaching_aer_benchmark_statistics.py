"""Synthetic full-factor checks for pairing, multiplicity and NI boundaries."""
import json
from pathlib import Path
import tempfile
import unittest
from src.body.evaluation.reaching_aer_benchmark.statistics import summarize


class StatisticalPipeline(unittest.TestCase):
    def test_three_seed_session_averaging_and_registered_families(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name in ('scores','tables','figures'):
                (root/name).mkdir()
            rows=[]
            def add(scope,animal,day,method,value,seconds):
                for seed in (0,1,2):
                    score=value+(seed-1)*.001
                    rows.append(dict(scope=scope,animal=animal,session=f'{animal}_{day}',date=f'date{day:02d}',
                        method=method,seed=seed,context_seconds=seconds,r2_mean=score,r2_xy=[score,score],
                        r2_variance_weighted=score,target_variance_xy=[1.,1.],rmse_mm_s=1.,query_count=100))
            for animal in ('indy','loco'):
                for day in range(10):
                    fold=day//2
                    for seconds in (30,60):
                        for method,value in [('frozen',.1),('moments',.11),('e1',.12),('aer',.2),
                            ('static_moments',.13),('static_no_context',.09),('mean_code',.17),('donor_code',.16),
                            ('fixed_gate',.18),('fixed_code',.17),('fixed_both',.14),('no_moments',.08)]:
                            add(f'A/{animal}/{fold}',animal,day,method,value,seconds)
                        add(f'A_multisession/{animal}/{fold}',animal,day,'frozen',.14,seconds)
                        for method,value in [('frozen',.1),('aer',.2)]:
                            add(f'C/{fold}/specialist_{animal}',animal,day,method,value,seconds)
                            for budget,delta in [('fixed_total',-.011),('fixed_per_animal',.02)]:
                                for kind in ('shared_joint','animal_input_joint'):
                                    add(f'C/{fold}/{budget}/{kind}',animal,day,method,value+delta,seconds)
                        direction='loco_to_indy' if animal=='indy' else 'indy_to_loco'
                        for budget in ('natural','matched'):
                            for method,value in [('frozen',.0),('moments',.01),('aer',.05)]:
                                add(f'B/{direction}/{budget}',animal,day,method,value,seconds)
            (root/'scores/core_scores.json').write_text(json.dumps(rows))
            summarize(root)
            result=json.loads((root/'tables/core_primary_statistics.json').read_text())
            self.assertEqual([sum(r['family']==f for r in result) for f in
                              ('A_replication','B_transfer','C_noninferiority')],[12,8,8])
            for r in result:
                self.assertEqual(r['sessions'],10)
                if r['family']=='C_noninferiority':
                    self.assertEqual(r['status'],'insufficient evidence' if 'fixed_total' in r['comparison'] else 'supported')
            self.assertTrue((root/'figures/core_paired_contrasts.png').exists())
            # Incomplete seeds must stop the report, not silently shrink/average.
            (root/'scores/core_scores.json').write_text(json.dumps(rows[1:]))
            with self.assertRaises(RuntimeError):
                summarize(root)


if __name__=='__main__':
    unittest.main()
