"""Common/native adaptation scopes, frozen sources, context and query reset semantics."""
import unittest
import numpy as np
import torch
from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_phasec3 import initial_source
from src.body.models.reaching_phasec3_aer import MatchedEncoderAER
from src.body.data.reaching_phasec3_cross import CrossSession,CrossAccess
from src.body.trainers.reaching_phasec3_aer import CrossExperiment


class AERContracts(unittest.TestCase):
    def adapter(self,encoder,kind):
        torch.manual_seed(32)
        return MatchedEncoderAER(initial_source(encoder,'F',0),
            {'neural_mean':np.zeros(96),'neural_std':np.ones(96)},kind)

    def test_zero_modulation_matches_source(self):
        raw=torch.randn(2,100,96)
        for encoder in ('GRU','TCN'):
            for kind in ('common','native'):
                model=self.adapter(encoder,kind)
                from src.body.models.reaching_phasec2_aer import AERParameters
                zero=torch.zeros(11);p=AERParameters(torch.zeros(96),torch.ones(96),torch.tensor(0.),
                    torch.tensor(1.),zero,zero,zero,model.operators(zero))
                torch.testing.assert_close(model.state(raw,p),model.base.state(raw),atol=2e-6,rtol=2e-6)
                audit=model.modulation_audit()
                self.assertEqual(audit['target_outputs'],12);self.assertEqual(audit['independent_operator_directions'],11)
                self.assertEqual('native' in p.operators,kind=='native')

    def test_context_states_are_fixed_windows(self):
        raw=torch.randn(130,96);context=NeuralContext((raw,),np.asarray([[0,130]]),.52)
        for encoder in ('GRU','TCN'):
            model=self.adapter(encoder,'common')
            actual=model.initial_latents(context)[0]
            expected=torch.cat([model.base.state(raw[o-99:o+1][None]) for o in range(99,130)])
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)

    def test_context_latents_map_trimmed_chunks_to_global_timeline(self):
        experiment=CrossExperiment.__new__(CrossExperiment)
        experiment.device=torch.device('cpu')
        timeline=np.arange(500*16,dtype=np.float32).reshape(500,16)
        experiment.frozen_timeline=lambda data,model: timeline
        raw=torch.zeros(193,96)  # interval [40,240) after seven-bin trimming
        context=NeuralContext((raw,),np.asarray([[40,240]]),.8)
        actual=experiment.context_latents(object(),context,object())[0].numpy()
        np.testing.assert_array_equal(actual,timeline[40:134])
        self.assertEqual(len(actual),len(raw)-99)

    def test_nonzero_native_gradients_and_source_frozen(self):
        raw=torch.randn(2,100,96)
        for encoder in ('GRU','TCN'):
            model=self.adapter(encoder,'native')
            from src.body.models.reaching_phasec2_aer import AERParameters
            code=torch.randn(11,requires_grad=True)
            p=AERParameters(torch.zeros(96),torch.ones(96),torch.tensor(.5),torch.tensor(1.),
                code,code,code,model.operators(code))
            loss=model.state(raw,p).square().mean()+model.penalty(p)[0]
            loss.backward()
            self.assertTrue(torch.isfinite(code.grad).all());self.assertGreater(float(code.grad.abs().sum()),0.)
            self.assertTrue(all(p.grad is None for p in model.base.parameters()))
            native=list(model.native_basis.parameters()) if encoder=='GRU' else [model.native_basis]
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0 for p in native))

    def test_cross_query_neural_support_ends_at_origin(self):
        from types import SimpleNamespace
        data=CrossSession.__new__(CrossSession)
        raw=np.repeat(np.arange(500,dtype=np.float32)[:,None],96,axis=1)
        y=np.repeat(np.arange(500,dtype=np.float32)[:,None],2,axis=1)
        data.raw={'train':SimpleNamespace(spikes=raw)}
        data.aligned={'train':SimpleNamespace(velocity=y)}
        x,truth=data.query('train',np.asarray([109,200]),torch.device('cpu'),horizons=(0,16,32,64,96))
        self.assertEqual(tuple(x.shape),(2,100,96))
        np.testing.assert_array_equal(x[:,-1,0].numpy(),[109,200])
        np.testing.assert_array_equal(truth[:,:,0].numpy(),np.asarray([109,200])[:,None]+[0,16,32,64,96])

    def test_fold_test_is_not_training_or_selection(self):
        import tempfile
        from pathlib import Path
        from src.body.data.reaching_phasec import write_csv
        with tempfile.TemporaryDirectory(prefix='phasec3_cross_access_') as temporary:
            root=Path(temporary)
            write_csv(root/'rolling_folds.csv',[dict(fold_id='fold1',session_id=role,role=role)
                for role in ('source','train','validation','fold_test')])
            access=CrossAccess(root,'fold1')
            for purpose in ('training','basis','checkpoint_selection','validation_oracle'):
                with self.assertRaises(PermissionError):
                    access.check('fold_test',purpose)
            with self.assertRaises(PermissionError):
                access.check('fold_test','final_evaluation')
            with self.assertRaises(FileNotFoundError):
                access.check('fold_test','final_evaluation',adapter_kind='common')


if __name__=='__main__':
    unittest.main()
