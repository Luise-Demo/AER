"""Interrupt after an atomic last.pt write; resumed training must equal uninterrupted.
This engineering check uses synthetic input and never enters formal fit directories.
"""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from src.emotion_video_baselines.common import load_config,save_json,stamp
from src.emotion_video_baselines import train

cfg=deepcopy(load_config());cfg['train'].update(max_epochs=3,batch_size=4,patience=15)
root=Path(cfg['output_root'])/'engineering_tests'/'resume';root.mkdir(parents=True,exist_ok=True)
for sub in ['continuous','interrupted']:
    (root/sub).mkdir(exist_ok=True)
    assert not (root/sub/'last.pt').exists(), 'This test is intended to run once per isolated engineering directory'
rng=np.random.default_rng(123);x=torch.tensor(rng.normal(0,.1,(18,59,2000)).astype('float32'),device='cuda:0');y=torch.tensor(np.tile([0,1,2],6),device='cuda:0')
d=pd.DataFrame({'row_index':np.arange(18),'trial_uid':[f'synthetic_{i}' for i in range(18)],'group_id':[f'g{i}' for i in range(18)],
                'logical_trial_id':[f'0:{i}' for i in range(18)],'session_id':0,'date':'synthetic','label':y.cpu().numpy(),'split':['train']*12+['val']*3+['test']*3})
task={'protocol':'SMOKE','fold':'resume','model':'cnn','seed':123}
train.fit_deep(task,cfg,d,x,y,root/'continuous',torch.device('cuda:0'))
original=train.atomic_torch
class SimulatedInterrupt(Exception):pass

def interrupt_after_last(path,obj):
    original(path,obj)
    if path.name=='last.pt' and obj['epoch']==1:raise SimulatedInterrupt('Deliberate engineering test interruption')
try:
    with patch.object(train,'atomic_torch',interrupt_after_last):train.fit_deep(task,cfg,d,x,y,root/'interrupted',torch.device('cuda:0'))
except SimulatedInterrupt:pass
train.fit_deep(task,cfg,d,x,y,root/'interrupted',torch.device('cuda:0'))
a=torch.load(root/'continuous'/'last.pt',weights_only=False,map_location='cpu');b=torch.load(root/'interrupted'/'last.pt',weights_only=False,map_location='cpu')
for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)
for name in ['train_loss','val_loss','val_macro_f1']:
    np.testing.assert_array_equal([h[name] for h in a['history']],[h[name] for h in b['history']])
pd.testing.assert_frame_equal(pd.read_csv(root/'continuous'/'predictions.csv'),pd.read_csv(root/'interrupted'/'predictions.csv'))
save_json(root/'verification.json',{'status':'passed','created_at':stamp(),'synthetic_only':True,'interrupted_after_epoch':1,'resumed_epochs':2,
                                  'weights_bitwise_equal':True,'loss_and_validation_history_equal':True,'predictions_equal':True})
print('RESUME_EQUIVALENCE_PASSED',flush=True)
