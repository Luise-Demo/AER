import numpy as np
import torch
import unittest
from src.emotion_video_baselines.models import GRU
from src.emotion_video_baselines.fulltrial import FullTrialGRU
from src.emotion_video_baselines.fulltrial_report import metrics, mean_sd


def test_padding_keeps_valid_prediction_and_full_gradient():
    cfg={'input':{'channels':59},'models':{'gru':{'hidden_size':64}}}
    torch.manual_seed(19);model=FullTrialGRU(cfg).double()
    a=torch.randn(1,59,7,dtype=torch.float64)
    b=torch.randn(1,59,19,dtype=torch.float64)
    separate=model(a,torch.tensor([7]))
    padded=torch.full((2,59,23),3.25,dtype=torch.float64)
    padded[0,:,:7]=a[0];padded[1,:,:19]=b[0];padded.requires_grad_(True)
    mixed=model(padded,torch.tensor([7,19]))
    torch.testing.assert_close(separate,mixed[:1],atol=1e-12,rtol=0)
    torch.testing.assert_close(mixed,model(padded.flip(0),torch.tensor([19,7])).flip(0),atol=1e-12,rtol=0)
    mixed.sum().backward()
    assert padded.grad[0,:,7:].count_nonzero()==0 and padded.grad[1,:,19:].count_nonzero()==0
    assert padded.grad[0,:,0].abs().sum()>0
    ref=GRU(cfg).double();ref.load_state_dict(model.state_dict())
    torch.testing.assert_close(ref(a),separate,atol=1e-12,rtol=0)


def test_missing_positive_is_na_but_macro_keeps_three_classes():
    correct=metrics([0],[0]);wrong=metrics([0],[2])
    assert correct['macro_f1']==1/3 and correct['balanced_accuracy']==1
    assert wrong['macro_f1']==0 and wrong['balanced_accuracy']==0
    assert np.isnan(correct['positive_recall']) and np.isnan(correct['positive_precision'])
    assert wrong['positive_precision']==0 and np.isnan(wrong['positive_to_negative_fraction'])


def test_delta_uses_common_valid_seed_pairs():
    a=np.array([np.nan,.2,.8]);b=np.array([.9,.5,np.nan])
    mean,sd,n=mean_sd(b-a)
    assert np.isclose(mean,.3) and np.isnan(sd) and n==1
    assert not np.isclose(mean,mean_sd(b)[0]-mean_sd(a)[0])


class FullTrialChecks(unittest.TestCase):
    def test_padding_and_gradient(self):
        test_padding_keeps_valid_prediction_and_full_gradient()

    def test_missing_class(self):
        test_missing_positive_is_na_but_macro_keeps_three_classes()

    def test_paired_na(self):
        test_delta_uses_common_valid_seed_pairs()
