"""Final transfer cannot begin with an absent, empty, altered or wrong-scope lock."""
import tempfile
from pathlib import Path
import unittest
from src.body.data.reaching_phasec import write_json, digest
from src.body.evaluation.run_reaching_phasec1_final_transfer import FinalAccess
from src.body.data.odoherty_reaching import select_channel_indices


class FinalTransferContracts(unittest.TestCase):
    def test_access_rejects_missing_empty_and_changed_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            access = FinalAccess(root, ['loco_20170213_02'], 'reserved')
            with self.assertRaises(FileNotFoundError):
                access.check('loco_20170213_02', 'locked_final_evaluation')
            path = root / 'RETROSPECTIVE_MODEL_LOCK.json'
            write_json(path, dict(status='locked', artifact_hashes={}))
            with self.assertRaises(PermissionError):
                access.check('loco_20170213_02', 'locked_final_evaluation')
            weights = root / 'weights.pt'
            weights.write_bytes(b'immutable test weights')
            write_json(path, dict(status='locked', artifact_hashes={str(weights): digest(weights)}))
            access.check('loco_20170213_02', 'locked_final_evaluation')
            self.assertTrue((root / 'final_session_access.jsonl').exists())
            weights.write_bytes(b'changed')
            with self.assertRaises(RuntimeError):
                access.check('loco_20170213_02', 'locked_final_evaluation')

    def test_final_access_has_no_training_purpose_or_unreserved_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            access = FinalAccess(Path(tmp), ['loco_20170213_02'], 'reserved')
            for sid, purpose in [('loco_20170210_03', 'locked_final_evaluation'),
                                 ('loco_20170213_02', 'training'), ('indy_20161024_03', 'basis')]:
                with self.assertRaises(PermissionError):
                    access.check(sid, purpose)

    def test_channel_mapping_cannot_fill_missing_or_duplicate_slots(self):
        registry = ['M1 1', 'M1 2']
        self.assertEqual(select_channel_indices(['S1 1', 'M1 2', 'M1 1'], neural_region='M1',
                                               channel_registry=registry).tolist(), [2, 1])
        for names in [['M1 1'], ['M1 1', 'M1 2', 'M1 2']]:
            with self.assertRaises(ValueError):
                select_channel_indices(names, neural_region='M1', channel_registry=registry)


if __name__ == '__main__':
    unittest.main()
