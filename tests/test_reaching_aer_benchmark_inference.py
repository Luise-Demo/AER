"""End-to-end synthetic inference/scoring with real HDF5 capability boundaries."""
import json
from pathlib import Path
import tempfile
import unittest
import h5py
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.contracts import digest,seal,write_json
from src.body.models.reaching_aer_benchmark import current_model,BenchmarkAER,BenchmarkE1
from src.body.evaluation.reaching_aer_benchmark.predict import predict_job,score_all
from src.body.evaluation.reaching_aer_benchmark.costs import support_union


def synthetic_file(path):
    times=np.arange(0,63.004,.004)
    with h5py.File(path,'w') as f:
        f['t']=times[None]
        f['finger_pos']=np.stack([times*0,-np.sin(times)/10,-np.cos(times*.7)/10])
        names=f.create_dataset('chan_names',(1,96),dtype=h5py.ref_dtype)
        spikes=f.create_dataset('spikes',(1,96),dtype=h5py.ref_dtype)
        for c in range(96):
            name=f.create_dataset(f'name{c}',data=np.asarray([ord(x) for x in f'M1 {c+1:03d}'],dtype='uint16')[:,None])
            names[0,c]=name.ref
            stream=f.create_dataset(f'unit{c}',data=np.arange(.001+c*.00001,63,.04+.0001*c)[None])
            spikes[0,c]=stream.ref


class SyntheticInference(unittest.TestCase):
    def test_all_core_variants_and_independent_scoring_resume(self):
        torch.manual_seed(0);torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for name in ('source','target'):
                synthetic_file(root/f'{name}.mat')
            rows=[dict(session=s,animal='indy',date=s,path=str(root/f'{s}.mat'),
                       metadata=dict(recording_start_s=0.,recording_end_s=63.)) for s in ('source','target')]
            write_json(root/'manifests/data_qc.json',rows)
            job=dict(id='synthetic',scope='A/indy/0',train=['source'],test=['target'],seed=0,
                     adapters=['e1','aer','static_moments','static_no_context'],animal_input=False)
            write_json(root/'manifests/core_jobs.json',[job])
            task=root/'runs/core/synthetic';(task/'base').mkdir(parents=True)
            stats=dict(neural_mean=[0.]*96,neural_std=[1.]*96,velocity_mean=[0.]*2,velocity_std=[1.]*2)
            write_json(task/'normalization.json',stats)
            base=current_model();torch.save(dict(model=base.state_dict()),task/'base/best.pt')
            for kind in job['adapters']:
                (task/kind).mkdir()
                model=BenchmarkE1(base,stats) if kind=='e1' else BenchmarkAER(base,stats,mode=kind)
                torch.save(dict(model=model.state_dict()),task/kind/'best.pt')
            torch.save(dict(mean=torch.zeros(11),donor=torch.zeros(11),checkpoint_sha256=digest(task/'aer/best.pt')),
                       task/'aer/code_bank.pt')
            seal(root/'locks/CORE_FINAL_MODEL_LOCK.json','final_model',[task/'base/best.pt'],synthetic_test_only=True)
            result=predict_job(root,job)
            self.assertEqual(result['predictions'],24)
            score_all(root)
            first=(root/'scores/core_scores.json').read_bytes()
            truths={p.name:digest(p) for p in (root/'scores/truth').glob('*.npz')}
            # A restart verifies saved predictions and preserves independent truth.
            predict_job(root,job);score_all(root)
            self.assertEqual(first,(root/'scores/core_scores.json').read_bytes())
            self.assertEqual(truths,{p.name:digest(p) for p in (root/'scores/truth').glob('*.npz')})
            access=[json.loads(x) for x in (root/'runs/prediction_access/synthetic.jsonl').read_text().splitlines()]
            self.assertFalse(any(r['kind']=='behavior' for r in access))

    def test_raw_support_union_preserves_gaps(self):
        self.assertAlmostEqual(support_union(np.asarray([[0,.016],[.02,.036]])),.032)
        self.assertAlmostEqual(support_union(np.asarray([[0,.016],[.01,.026]])),.026)


if __name__=='__main__':
    unittest.main()
