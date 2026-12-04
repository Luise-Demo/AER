import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from src.body.trainers.reaching_aer_benchmark.runtime import fit_current
from src.body.benchmarks.aer_benchmark.mpa import synthetic_native_check
from src.body.benchmarks.aer_benchmark.nomad import NoMADTimeSupport, permitted_causal_endpoints
from src.body.models.reaching_aer_benchmark import AnimalInputProjection, select_animal, current_model


class RuntimeContracts(unittest.TestCase):
    def test_resume_and_completed_contract_identity(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)
        model = torch.nn.Linear(3, 2)
        x, y = torch.randn(5, 3), torch.randn(5, 2)
        contract = dict(objective='current_only', data='synthetic', stage='contract_test')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            def batch(m, step):
                return m(x), y, x.new_zeros(())
            def validate(m):
                return -float((m(x)-y).square().mean())
            opt = torch.optim.AdamW(model.parameters(), lr=.01)
            fit_current(model, opt, directory=path, contract=contract, steps=3,
                        train_batch=batch, validation=validate, interval=1, allow_synthetic_cpu=True)
            state = copy.deepcopy(model.state_dict())
            fit_current(model, opt, directory=path, contract=contract, steps=3,
                        train_batch=batch, validation=validate, interval=1, allow_synthetic_cpu=True)
            for k, v in state.items():
                torch.testing.assert_close(v, model.state_dict()[k])
            with self.assertRaises(PermissionError):
                fit_current(model, opt, directory=path, contract={**contract, 'data':'changed'}, steps=3,
                            train_batch=batch, validation=validate, interval=1, allow_synthetic_cpu=True)

    def test_mpa_author_zero_adapter_and_reset(self):
        result = synthetic_native_check()
        self.assertFalse(result['paper_reproduction'])
        self.assertLess(result['zero_lora_max_abs'], 1e-6)

    def test_nomad_full_prediction_chain_and_warmup(self):
        c = NoMADTimeSupport(20, 20)
        c.require_unified()
        with self.assertRaises(ValueError):
            NoMADTimeSupport(20, 20, readout_history_bins=5).require_unified()
        y, t = permitted_causal_endpoints(np.ones((30, 2)), np.arange(30), c)
        self.assertEqual(t[0], 19)
        self.assertEqual(len(y), 11)

    def test_animal_inputs_do_not_share_weights(self):
        model = current_model()
        model.encoder.projection[0] = AnimalInputProjection()
        x = torch.randn(2, 10, 96)
        select_animal(model, 'indy')
        a = model.encoder(x)
        select_animal(model, 'loco')
        b = model.encoder(x)
        self.assertFalse(torch.equal(a, b))
        select_animal(model, 'indy')
        torch.testing.assert_close(a, model.encoder(x))


if __name__=='__main__':
    unittest.main()
