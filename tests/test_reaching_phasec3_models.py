"""Causal support, fixed teacher, objective isolation, and parameter eligibility."""
import unittest
import torch
from src.body.models.reaching_phasec3 import initial_source,StatelessCausalTCN


class EncoderContracts(unittest.TestCase):
    def test_only_width64_meets_parameter_budget(self):
        base=sum(p.numel() for p in initial_source('GRU','C',0).encoder.parameters())
        counts={w:sum(p.numel() for p in StatelessCausalTCN(w).parameters()) for w in (32,48,64)}
        self.assertEqual(base,32208)
        self.assertEqual([w for w,n in counts.items() if abs(n/base-1)<=.15],[64])

    def test_prefix_causality_and_no_query_carry(self):
        for enc in ('GRU','TCN'):
            model=initial_source(enc,'C',0).eval()
            x=torch.randn(2,100,96)
            with torch.no_grad():
                full=model.encoder(x)
                changed=x.clone();changed[:,50:]+=10
                torch.testing.assert_close(full[:,:50],model.encoder(changed)[:,:50],rtol=0,atol=0)
                original=model(x)['current_velocity']
                model(torch.flip(x,dims=[1]))
                torch.testing.assert_close(original,model(x)['current_velocity'],rtol=0,atol=0)

    def test_objectives_share_initial_encoder_and_D0(self):
        for enc in ('GRU','TCN'):
            models=[initial_source(enc,family,1) for family in ('C','D','F')]
            for model in models[1:]:
                for key,value in models[0].encoder.state_dict().items():
                    self.assertTrue(torch.equal(value,model.encoder.state_dict()[key]))
                for key,value in models[0].velocity_decoder.state_dict().items():
                    self.assertTrue(torch.equal(value,model.velocity_decoder.state_dict()[key]))
            self.assertIsNone(models[0].dynamics)
            self.assertEqual(len(models[0].future_heads),0)
            self.assertIsNone(models[1].dynamics)
            self.assertEqual(len(models[1].future_heads),4)
            self.assertEqual(sum(p.numel() for p in models[2].dynamics.parameters()),1072)

    def test_teacher_is_independent_window_and_detached(self):
        for enc in ('GRU','TCN'):
            model=initial_source(enc,'F',0)
            x=torch.randn(2,196,96,requires_grad=True)
            teacher=model.teacher(x)
            self.assertFalse(teacher.requires_grad)
            expected=torch.stack([model.state(x[:,h:h+100]) for h in model.horizons],1)
            torch.testing.assert_close(teacher,expected,rtol=2e-6,atol=2e-6)
            with self.assertRaises(ValueError):
                model(x)

    def test_future_training_gradient_and_h0(self):
        for enc in ('GRU','TCN'):
            model=initial_source(enc,'F',2,history_bins=16)
            x=torch.randn(2,16,96)
            output=model(x)
            torch.testing.assert_close(output['current_velocity'],model.velocity_decoder(model.state(x)))
            output['future_velocity'].square().mean().backward()
            self.assertGreater(float(model.dynamics.field[-1].weight.grad.abs().sum()),0)
            self.assertGreater(float(model.encoder.projection[0].weight.grad.abs().sum()),0)


if __name__=='__main__':
    unittest.main()
