"""Scientific aggregation risks: partial time sensitivity and supervised separation."""
import json
from pathlib import Path
import tempfile
import unittest
from src.body.evaluation.reaching_aer_benchmark.auxiliary_statistics import external_statistics,diagnostic_statistics
from src.body.evaluation.reaching_aer_benchmark.frozen_cache import prepare_external_cache
from src.body.data.reaching_aer_benchmark.contracts import digest,write_json


class AuxiliaryStatistics(unittest.TestCase):
    def test_raw_query_cache_rejects_changed_data_or_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);raw=root/'raw.bin';raw.write_bytes(b'neural fixture')
            write_json(root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json',dict(synthetic=True,checkpoint=1))
            write_json(root/'manifests/data_qc.json',[dict(session='s',path=str(raw),sha256=digest(raw),
                metadata=dict(recording_start_s=0.,recording_end_s=63.))])
            job=dict(method='lfads',version='unified',test=['s'])
            prepare_external_cache(root,job);prepare_external_cache(root,job)
            provenance=next((root/'cache/external_frozen_query').glob('*.provenance.json'))
            row=json.loads(provenance.read_text())
            self.assertIn('checkpoint_lock_sha256',row['key'])
            self.assertIn('normalization_source',row['key'])
            self.assertLess(row['key']['interval_s'][0],63.)
            with self.assertRaises(PermissionError):prepare_external_cache(root,job,verify_only=True)
            write_json(root/'locks/EXTERNAL_FINAL_MODEL_LOCK.json',dict(synthetic=True,checkpoint=2))
            with self.assertRaises(PermissionError):prepare_external_cache(root,job)

    def test_external_full_cohort_primary_and_subset_time_sensitivity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name in ('scores','tables','figures'):(root/name).mkdir()
            rows=[]
            for day in range(10):
                for budget in ('single_source','multisource'):
                    for version in ('unified','native_time'):
                        if version=='native_time' and day>=2:continue
                        for method,value in [('gru',.10),('aer',.30),('snn',.05),('mpa',.20),('lfads',.15),('nomad',.25)]:
                            for seconds in (30,60):
                                for seed in (0,1,2):
                                    rows.append(dict(scope=f'D/indy/fold{day//2}/{budget}/{version}',budget=budget,
                                        version=version,session=f's{day}',date=f'd{day}',method=method,
                                        context_seconds=seconds,seed=seed,r2_mean=value+seed*.001,
                                        rmse_mm_s=2.,query_count=100))
            (root/'scores/external_scores.json').write_text(json.dumps(rows))
            result=external_statistics(root)
            primary=[r for r in result['contrasts'] if r['family']=='D_primary']
            self.assertEqual(len(primary),8)
            self.assertTrue(all(r['sessions']==10 and r['status']=='supported' for r in primary))
            self.assertTrue(all(r['sessions']==2 and abs(r['mean'])<1e-10 for r in result['time_sensitivity']))
            (root/'scores/external_scores.json').write_text(json.dumps(rows[1:]))
            with self.assertRaises(RuntimeError):external_statistics(root)

    def test_diagnostics_remain_separate_from_same_session_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name in ('scores','tables','figures'):(root/name).mkdir()
            base=[];diagnostics=[];same=[]
            for animal in ('indy','loco'):
                direction='indy_to_loco' if animal=='loco' else 'loco_to_indy'
                for day in range(10):
                    for seed in (0,1,2):
                        row=dict(scope=f'B/{direction}/natural',animal=animal,session=f'{animal}_{day}',date=f'd{day}',
                            seed=seed,rmse_mm_s=2.,query_count=100)
                        base.append(dict(row,method='aer',context_seconds=60,r2_mean=-.2))
                        for method,value in [('readout',.0),('input',.1),('both',.2)]:
                            for seconds in (5,30,60):
                                diagnostics.append(dict(row,method=method,label_seconds=seconds,r2_mean=value))
                        if animal=='loco':
                            for method in ('ridge','gru'):same.append(dict(row,method=method,r2_mean=.7))
            for name,rows in [('core',base),('diagnostics',diagnostics),('same_session',same)]:
                (root/'scores'/f'{name}_scores.json').write_text(json.dumps(rows))
            result=diagnostic_statistics(root)
            self.assertEqual(len(result['contrasts']),18)
            self.assertTrue(all(abs(r['mean']-.4)<1e-10 for r in result['contrasts'] if r['repair']=='both'))
            self.assertEqual(len(result['same_session_supervised_reference']),2)
            self.assertTrue(all(abs(r['mean']-.7)<1e-10 for r in result['same_session_supervised_reference']))


if __name__=='__main__':unittest.main()
