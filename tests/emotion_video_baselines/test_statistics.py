import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,balanced_accuracy_score,accuracy_score
from src.emotion_video_baselines.analysis import Bootstrap,cm_scores,mmd

class Statistics(unittest.TestCase):
    def test_confusion_metrics_independent(self):
        y=np.array([0,1,2,0,1,2,2]);p=np.array([0,1,0,1,1,2,1])
        cm=np.bincount(3*y+p,minlength=9).reshape(3,3)
        np.testing.assert_allclose(cm_scores(cm)[0],[accuracy_score(y,p),balanced_accuracy_score(y,p),f1_score(y,p,average='macro')])
    def test_repeated_presentations_bootstrap_together(self):
        p=pd.DataFrame({'group_id':['x','x','y'],'true_label':[0,0,1],'predicted_label':[0,1,1]})
        b=Bootstrap({'bootstrap_seed':5,'bootstrap_replicates':100})
        result=b.distribution(p)
        draws=b.draws(['x','y'])
        expected=[]
        for nx,ny in draws:
            true=np.array([0,0]*nx+[1]*ny);guess=np.array([0,1]*nx+[1]*ny)
            expected.append(f1_score(true,guess,labels=[0,1,2],average='macro',zero_division=0))
        np.testing.assert_allclose(result[:,2],expected)
    def test_cohort_streams_and_pairing(self):
        b=Bootstrap({'bootstrap_seed':5,'bootstrap_replicates':100})
        np.testing.assert_array_equal(b.draws(['a','b','c']),b.draws(['b','c','a']))
        self.assertFalse(np.array_equal(b.draws(['a','b','c']),b.draws(['x','y','z'])))
    def test_mmd_unbiased_excludes_diagonal(self):
        a=np.array([[0.],[0.]]);b=np.array([[1.],[1.]])
        self.assertAlmostEqual(mmd(a,b,1.),2-2*np.exp(-1))

if __name__=='__main__':unittest.main()
