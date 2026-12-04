from pathlib import Path
import copy
from tempfile import TemporaryDirectory
import unittest
import torch
from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import write_json
from src.body.trainers.reaching_phasec2_ldf_source import SOURCE_CONFIG, initial_ldf, require_future_selection, verify_resolved_future_config
from src.body.trainers.reaching_phasec2_ldf_adapter import selected_ldf_arm


class LDFSourceContractTests(unittest.TestCase):
    def test_actual_source_config_reconstructs_paired_initialization(self):
        config, _ = load_config(SOURCE_CONFIG)
        future, _ = load_config('configs/reaching/phaseC2_part_c.yaml')
        root = Path(future['outputs']['phaseC2_root']).resolve()
        verify_resolved_future_config(future, root)
        changed = copy.deepcopy(future)
        changed['phaseC1']['learning_rate'] *= 2
        with self.assertRaisesRegex(PermissionError, 'inherited'):
            verify_resolved_future_config(changed, root)
        for field in ('latent_model', 'dynamics_defaults'):
            self.assertEqual(config[field], future[field])
        first, audit = initial_ldf(config, 1, torch.device('cpu'))
        second, _ = initial_ldf(config, 1, torch.device('cpu'))
        self.assertTrue(audit['initial_encoder_and_D0_equal_reconstructed_M6'])
        self.assertEqual(sum(p.numel() for p in first.parameters()), 35506)
        for key, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)

    def test_future_gate_and_own_adapter_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / 'PART_C_PROTOCOL_LOCK.json', dict(status='locked', artifact_hashes={}))
            with self.assertRaisesRegex(PermissionError, 'wait'):
                require_future_selection(dict(outputs=dict(phaseC2_root=folder)))
        template = dict(id='m3_AER2_r8_d6_o1', base='m3', location='AER2', rank=8, dof=6, objective='current')
        result = selected_ldf_arm(dict(selected_arms=dict(m3=template)))
        self.assertEqual(result['id'], 'ldf_AER2_r8_d6_o1')
        self.assertEqual(result['base'], 'ldf')
        self.assertEqual({k: v for k, v in result.items() if k not in ('base', 'id')},
                         {k: v for k, v in template.items() if k not in ('base', 'id')})


if __name__ == '__main__':
    unittest.main()
