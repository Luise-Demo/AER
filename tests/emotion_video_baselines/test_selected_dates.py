import unittest
import numpy as np
from src.emotion_video_baselines.selected_dates import largest_remainder
from src.emotion_video_baselines.selected_dates_statistics import metrics,from_confusion,mean_sd


class SelectedDateChecks(unittest.TestCase):
    def test_largest_remainder_and_chronological_tie(self):
        np.testing.assert_array_equal(largest_remainder([1,1,1],2)[0],[1,1,0])
        np.testing.assert_array_equal(largest_remainder([30,31,28],87)[0],[29,30,28])
        np.testing.assert_array_equal(largest_remainder([29,30,32],83)[0],[27,27,29])
        np.testing.assert_array_equal(largest_remainder([26,31,30],82)[0],[25,29,28])

    def test_absolute_bias_precedes_seed_average(self):
        y=[0,1,2,2]
        a=metrics(y,[0,0,2,2]);b=metrics(y,[1,1,2,2])
        self.assertEqual(a['negative_bias_pp'],25)
        self.assertEqual(b['negative_bias_pp'],-25)
        self.assertEqual(np.mean([a['negative_bias_pp'],b['negative_bias_pp']]),0)
        self.assertEqual(np.mean([a['abs_negative_bias_pp'],b['abs_negative_bias_pp']]),25)

    def test_positive_na_and_fixed_class_macro_f1(self):
        a=metrics([0],[0]);self.assertTrue(np.isnan(a['positive_recall']));self.assertTrue(np.isnan(a['positive_precision']))
        self.assertEqual(a['macro_f1'],1/3);self.assertEqual(a['balanced_accuracy'],1)
        b=metrics([0,1,2],[0,1,1]);self.assertEqual(b['positive_recall'],0);self.assertTrue(np.isnan(b['positive_precision']))
        self.assertEqual(b['negative_fp'],0)

    def test_weighted_bias_uses_resampled_true_proportion(self):
        cm=np.array([[1,0,0],[1,0,0],[0,0,1]])
        base=from_confusion(cm);resampled=from_confusion(cm*np.array([3,1,2])[:,None])
        self.assertAlmostEqual(base['negative_bias_pp'],100/3)
        self.assertAlmostEqual(resampled['negative_bias_pp'],100/6)
        self.assertAlmostEqual(resampled['abs_negative_bias_pp'],100/6)

    def test_na_difference_support(self):
        a=np.array([.5,np.nan,.2]);b=np.array([.1,.8,np.nan]);mean,sd,n=mean_sd(a-b)
        self.assertAlmostEqual(mean,.4);self.assertEqual(n,1);self.assertTrue(np.isnan(sd))
