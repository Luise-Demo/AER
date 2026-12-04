"""Label alignment, paired schedules, and exact source objective contracts."""
import unittest
import torch
from src.body.models.reaching_phasec3 import initial_source
from src.body.trainers.reaching_phasec3 import window_indices,permutation,objective,current_validation


class TrainingContracts(unittest.TestCase):
    def test_window_support_and_independent_teachers(self):
        centers=torch.tensor([109,300])
        for length in (16,32,64,100):
            ix=window_indices(centers,length,96)
            self.assertTrue(torch.equal(ix[:,length-1],centers))
            for h in (16,32,64,96):
                expected=window_indices(centers+h,length)
                self.assertTrue(torch.equal(ix[:,h:h+length],expected))

    def test_shuffle_pairing_and_epoch_resume(self):
        self.assertTrue(torch.equal(permutation(199,1,4),permutation(199,1,4)))
        self.assertFalse(torch.equal(permutation(199,1,4),permutation(199,1,5)))
        self.assertEqual(sorted(permutation(199,1,4).tolist()),list(range(199)))

    def test_objective_terms_and_target_alignment(self):
        x=torch.randn(2,112,96);y=torch.randn(2,2);future=torch.randn(2,4,2)
        for family,keys in [('C',{'current'}),('D',{'current','future_behavior'}),
                            ('F',{'current','future_behavior','latent_teacher'})]:
            model=initial_source('TCN',family,0,history_bins=16)
            loss,parts=objective(model,x,y,future)
            self.assertEqual(set(parts),keys)
            torch.testing.assert_close(loss,sum(parts.values()))
            loss.backward()
            self.assertTrue(torch.isfinite(model.velocity_decoder.weight.grad).all())

    def test_current_validation_never_rolls_future(self):
        model=initial_source('GRU','F',0,history_bins=16)
        def forbidden(*args,**kwargs):
            raise AssertionError('Validation should not compute future predictions')
        model.dynamics.forward=forbidden
        result=current_validation(model,torch.randn(100,96),torch.randn(100,2),torch.arange(20,90),32)
        self.assertEqual(result['num_samples'],70)


if __name__=='__main__':
    unittest.main()
