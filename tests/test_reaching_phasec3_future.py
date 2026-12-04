"""Zero correction, common functional coordinates, and frozen-source future gradients."""
import unittest
import torch
from src.body.models.reaching_phasec3 import initial_source
from src.body.models.reaching_context_adaptation import FunctionBasis,freeze
from src.body.models.reaching_phasec3_future import (source_future,new_oracle,oracle_prediction,
    oracle_function,corrected_future,fit_callable_basis,SharedFutureCode)
from src.body.trainers.reaching_phasec3_future import CrossFutureExperiment


class FutureContracts(unittest.TestCase):
    def test_zero_correction_and_horizon_grid(self):
        z=torch.randn(8,16)
        for family,outputs in (('D',8),('F',16)):
            base=freeze(initial_source('GRU',family,0));oracle=new_oracle(base)
            torch.testing.assert_close(source_future(base,z),oracle_prediction(base,oracle,z))
            self.assertEqual(tuple(source_future(base,z).shape),(8,4,2))
            basis=FunctionBasis(torch.zeros(17,outputs),torch.zeros(4,17,outputs))
            torch.testing.assert_close(source_future(base,z),corrected_future(base,basis,z,torch.zeros(4)))

    def test_function_basis_handles_four_direct_heads_without_sharing_F_basis(self):
        torch.manual_seed(56);bank=torch.randn(400,16)
        for outputs in (8,16):
            weights=torch.randn(7,17,outputs)*.001
            design=torch.cat((bank,torch.ones(len(bank),1)),1)
            functions=torch.einsum('ni,sio->sno',design,weights)
            basis,info=fit_callable_basis(bank,functions)
            self.assertEqual(tuple(basis.mean.shape),(17,outputs));self.assertEqual(info['basis_rank'],4)
            self.assertLess(info['callable_distillation_rmse'],1e-8)

    def test_shared_future_gradients_do_not_touch_source(self):
        torch.manual_seed(44);z=torch.randn(8,16)
        for family,outputs in (('D',8),('F',16)):
            base=freeze(initial_source('TCN',family,0));code=SharedFutureCode()
            basis=freeze(FunctionBasis(torch.zeros(17,outputs),torch.randn(4,17,outputs)*.0001))
            prediction=corrected_future(base,basis,z,code())
            prediction.square().mean().backward()
            self.assertTrue(torch.isfinite(code.coefficients.grad).all())
            self.assertGreater(float(code.coefficients.grad.abs().sum()),0.)
            self.assertTrue(all(p.grad is None for p in base.parameters()))

    def test_context_diagnostics_use_only_neural_inputs_and_have_common_width(self):
        import numpy as np
        from src.body.data.reaching_phasec import NeuralContext
        from src.body.models.reaching_phasec3_aer import MatchedEncoderAER
        from src.body.models.reaching_phasec2_aer import AERParameters
        raw=torch.randn(230,96);context=NeuralContext((raw,),np.asarray([[0,230]]),.92)
        for encoder in ('GRU','TCN'):
            for family,outputs in (('D',8),('F',16)):
                experiment=CrossFutureExperiment.__new__(CrossFutureExperiment)
                experiment.device=torch.device('cpu');experiment.spec={'diagnostic_stride':16}
                experiment.model=MatchedEncoderAER(initial_source(encoder,family,0),
                    {'neural_mean':np.zeros(96),'neural_std':np.ones(96)},'common')
                freeze(experiment.model);experiment.base=experiment.model.base
                zero=torch.zeros(11)
                p=AERParameters(torch.zeros(96),torch.ones(96),torch.tensor(0.),torch.tensor(1.),zero,zero,zero,
                    experiment.model.operators(zero))
                basis=FunctionBasis(torch.zeros(17,outputs),torch.zeros(4,17,outputs))
                features=experiment.neural_context_diagnostics(context,p,basis,torch.zeros(4))
                self.assertEqual(tuple(features.shape),(12,));self.assertTrue(torch.isfinite(features).all())


if __name__=='__main__':
    unittest.main()
