from src.scripts.viseeg_session_classification.common import ROOT,read,write,digest,tensor_hash,save_checkpoint,load_checkpoint,seed_all,now
from pathlib import Path
import numpy as np
import torch
RUN='20261203_sub87737672_eegnet_aer'
OUT=ROOT/'outputs/viseeg_eegnet_aer'/RUN
REPORT=ROOT/'reports/viseeg_eegnet_aer'/RUN
BUNDLE=ROOT/'data/raw/VISEEG_bundle_20261128'
CROSS=BUNDLE/'result_report/VISEEG_EEGNet_cross_day/sub-87737672/position5'
PROPOSAL=ROOT/'reports/viseeg_session_classification/20261202_sub87737672_split_proposal'
CONFIG=ROOT/'configs/viseeg_eegnet_aer/position5_primary.json'
S1=['S1_source5_454','S1_train12_1221','S1_train12_454matched','S1_static12_1221']
S2=['S2_input_continue','S2_input_pointwise']
def moments(x):
 x=x.astype('float64');m=x.mean((0,2),keepdims=True);s=x.std((0,2),keepdims=True);return m,np.maximum(s,1e-12),int((s<1e-12).sum())
def norm(x,m,s):return ((x.double()-m)/s).float()
def plan(ids,steps,seed,batch=32):
 rng=np.random.default_rng(seed);queue=[];rows=[]
 for i in range(steps):
  while len(queue)<batch:queue.extend(rng.permutation(ids).tolist())
  rows.append(queue[:batch]);queue=queue[batch:]
 return np.asarray(rows,dtype='int64')
def cpu_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
