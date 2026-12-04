import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from src.scripts.indy_code_teacher.access import permit
from src.scripts.indy_code_teacher.predict import day_average
from src.scripts.indy_code_teacher.register import schedule
from src.scripts.indy_code_teacher.score import run as score
from src.scripts.indy_code_teacher.spec import expected_keys,CONDITIONS

class TeacherContract(unittest.TestCase):
    def test_role_and_time_permissions(self):
        for stage,entry in [('fit','teacher_fit'),('local','teacher_local'),('select','select'),('late','diagnosis')]:
            permit('validation',stage,entry)
        for role,stage,entry in [('validation','fit','teacher_local'),('validation','local','teacher_fit'),
                ('validation','P','student'),('test','Q','student'),('test','late','diagnosis'),('train','select','select')]:
            with self.assertRaises(PermissionError):permit(role,stage,entry)

    def test_final_scoring_barrier(self):
        with tempfile.TemporaryDirectory() as path,patch('src.scripts.indy_code_teacher.score.truth_for') as reader:
            with self.assertRaises(PermissionError):score(SimpleNamespace(out=Path(path)))
            reader.assert_not_called()

    def test_donor_date_equal_weight(self):
        s=['indy_20160411_01','indy_20160411_02','indy_20160418_01']
        bank=dict(zip(s,map(torch.tensor,[0.,2.,5.])))
        self.assertEqual(day_average(bank,s).item(),3.)
        self.assertEqual(day_average(bank,s[2:]).item(),5.)

    def test_batch_date_balance(self):
        s=['indy_20160411_01','indy_20160411_02','indy_20160418_01']
        ids=schedule(s,100,np.random.default_rng(1))
        np.testing.assert_array_equal(np.bincount(ids),[25,25,50])
        np.testing.assert_array_equal(ids[ids<2],np.arange(50)%2)

    def test_final_matrix(self):
        keys=expected_keys()
        self.assertEqual(len(set(keys)),37)
        self.assertEqual(len(keys)*2*3*14,3108)
        for c in CONDITIONS:self.assertEqual(sum(model==c for model,_ in keys),7)
