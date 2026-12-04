from src.scripts.viseeg_eegnet_aer.common import ROOT,OUT as PREVIOUS,BUNDLE,CROSS,PROPOSAL,read,write,digest,load_checkpoint,tensor_hash,now,seed_all
from pathlib import Path
import numpy as np
import pandas as pd
CONFIG=ROOT/'configs/viseeg_eegnet_latent_drift/head64.json'
C=read(CONFIG);OUT=ROOT/'outputs/viseeg_eegnet_latent_drift'/C['run_id'];REPORT=ROOT/'reports/viseeg_eegnet_latent_drift'/C['run_id']
NAMES=['Center','Up','Down','Left','Right'];CN=['中心','上','下','左','右']
KEYS=['Frozen','Moments']+[f'S1_seed{i}' for i in range(3)]+[f'Expanded_seed{i}' for i in range(3)]
def bundle(key):return np.load(OUT/'features'/f'{key}.npz')
def metadata():return pd.read_csv(OUT/'trials.csv')
def groups(meta):
 d=meta[meta.display]
 result={'source_holdout':d[d.date=='2026-11-08'].index.to_numpy(),'date_1111':d[d.date=='2026-11-11'].index.to_numpy(),'date_1117':d[d.date=='2026-11-17'].index.to_numpy(),'added_train_767':d[d.primary_role=='added_train'].index.to_numpy(),'validation_376':d[d.primary_role=='validation'].index.to_numpy()}
 for s,g in d.groupby('session'):result[s]=g.index.to_numpy()
 return result
