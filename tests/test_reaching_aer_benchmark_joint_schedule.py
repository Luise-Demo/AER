from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.body.data.reaching_aer_benchmark.contracts import digest, identity, seal, write_json
from src.body.trainers.reaching_aer_benchmark.joint_training_v2 import fit_scope
from src.body.trainers.reaching_aer_benchmark.joint_training_v2 import training_context_seconds
from src.body.trainers.reaching_aer_benchmark.runtime import fit_current as actual_fit_current
from src.body.evaluation.reaching_aer_benchmark.joint_context_audit import audit_joint_training
from tests.test_reaching_aer_benchmark_inference import synthetic_file


class JointContextSchedule(unittest.TestCase):
    def test_each_animal_sees_both_budgets_at_equal_exposure(self):
        for updates in (1000, 2000):
            counts = Counter((step % 2, training_context_seconds(step, 2))
                             for step in range(updates))
            self.assertEqual(set(counts), {(0, 30), (0, 60), (1, 30), (1, 60)})
            self.assertEqual(set(counts.values()), {updates // 4})

    def test_per_animal_sequence_matches_specialist_and_resume(self):
        specialist = [training_context_seconds(step, 1) for step in range(1000)]
        self.assertEqual(specialist, [(30, 60)[step % 2] for step in range(1000)])
        for animal in (0, 1):
            joint = [training_context_seconds(step, 2) for step in range(2000)
                     if step % 2 == animal]
            self.assertEqual(joint, specialist)
        full = [training_context_seconds(step, 2) for step in range(2000)]
        resumed = full[:700] + [training_context_seconds(step, 2) for step in range(700, 2000)]
        self.assertEqual(resumed, full)

    def test_real_joint_fit_uses_versioned_balanced_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for animal in ('indy', 'loco'):
                for role in ('train', 'valid'):
                    sid = animal + '_' + role
                    path = root / (sid + '.mat')
                    synthetic_file(path)
                    rows.append(dict(session=sid, animal=animal, path=str(path)))
            job = dict(id='synthetic_joint_v2', scope='C/synthetic/shared_joint',
                       train=['indy_train', 'loco_train'], validation=['indy_valid', 'loco_valid'],
                       test=[], seed=0, base_mode='multi', adapters=['aer'],
                       update_multiplier=1, animal_input=False)
            write_json(root/'manifests/data_qc.json', rows)
            write_json(root/'manifests/core_jobs.json', [job])
            write_json(root/'protocol/base.resolved.json', dict(training=dict(
                base_updates=4, adapter_updates=4, batch_size=8)))
            effective_id = identity(dict(registered_job=job, technical_version='joint_context_v2'))
            write_json(root/'manifests/joint_context_training_identities.json',
                       dict(jobs={job['id']: dict(registered_job=job, effective_training_identity=effective_id)}))
            seal(root/'locks/CORE_TRAINING_LOCK.json', 'training', [root/'manifests/core_jobs.json'])
            seal(root/'locks/JOINT_CONTEXT_TRAINING_LOCK.json', 'training',
                 [root/'manifests/joint_context_training_identities.json'])
            def synthetic_fit(*args, **kwargs):
                return actual_fit_current(*args, allow_synthetic_cpu=True, **kwargs)
            with patch('src.body.trainers.reaching_aer_benchmark.joint_training_v2.fit_current',
                       side_effect=synthetic_fit):
                result = fit_scope(root, job)
            self.assertEqual(result['technical_identity']['effective_training_identity'], effective_id)
            records = [json.loads(line) for line in (root/'runs/core'/job['id']/'aer_sampling.jsonl').read_text().splitlines()]
            self.assertEqual({(r['session'], r['training_context_seconds']) for r in records},
                             {(animal + '_train', seconds) for animal in ('indy', 'loco') for seconds in (30, 60)})
            self.assertEqual(result['technical_identity']['technical_training_lock_sha256'],
                             digest(root/'locks/JOINT_CONTEXT_TRAINING_LOCK.json'))
            self.assertEqual(audit_joint_training(root)['status'], 'passed')
            self.assertEqual(audit_joint_training(root)['joint_jobs'], 1)
            with (root/'runs/core'/job['id']/'aer_sampling.jsonl').open('a') as stream:
                changed = dict(records[0], training_context_seconds=60)
                stream.write(json.dumps(changed)+'\n')
            with self.assertRaises(PermissionError):
                audit_joint_training(root)


if __name__ == '__main__':
    unittest.main()
