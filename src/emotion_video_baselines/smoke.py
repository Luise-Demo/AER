from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .models import build_model
from .train import set_seed,environment
from .common import save_json,digest,stamp


def smoke(cfg:dict):
    out=Path(cfg['output_root']);environment(cfg);assert torch.cuda.is_available()
    d=pd.read_csv(out/'split_manifest.csv');d=d[(d.protocol=='A')&(d.split=='train')]
    small=d.groupby('label',sort=True).head(4)
    x=torch.tensor(np.load(out/'eeg_scaled.npy')[small.row_index],device='cuda:0')
    y=torch.tensor(small.label.to_numpy(),dtype=torch.long,device='cuda:0')
    rows=[]
    for name in cfg['models']:
        set_seed(707);model=build_model(name,cfg).cuda();opt=torch.optim.Adam(model.parameters(),lr=.001)
        losses=[];start=time.perf_counter()
        for step in range(50):
            model.train();opt.zero_grad();logits=model(x);assert logits.shape==(12,3)
            loss=torch.nn.functional.cross_entropy(logits,y);loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            if hasattr(model,'constrain'):model.constrain()
            losses.append(float(loss.detach()))
        assert np.mean(losses[-5:])<np.mean(losses[:5]),f'Small-sample loss failed to decrease: {name}'
        model.eval()
        with torch.no_grad():
            all_pred=model(x);single=model(x[:1]);again=model(x[:1])
        torch.testing.assert_close(single,again,rtol=0,atol=0)
        torch.testing.assert_close(single,all_pred[:1],rtol=1e-4,atol=1e-5)
        p=out/'smoke_checkpoints';p.mkdir(exist_ok=True)
        torch.save(model.state_dict(),p/f'{name}.pt');restored=build_model(name,cfg).cuda().eval()
        restored.load_state_dict(torch.load(p/f'{name}.pt',weights_only=True))
        with torch.no_grad():torch.testing.assert_close(all_pred,restored(x),rtol=0,atol=0)
        row=dict(model=name,parameters=sum(p.numel() for p in model.parameters()),steps=50,first5_loss=np.mean(losses[:5]),last5_loss=np.mean(losses[-5:]),
                 seconds=time.perf_counter()-start,loss_curve=losses,save_restore_equal=True,trial_state_reset_verified=True)
        rows.append(row);print(row | {'loss_curve':'saved'},flush=True)
    save_json(out/'smoke.json',dict(status='passed',created_at=stamp(),development_only=True,trial_uids=small.trial_uid.tolist(),models=rows))
    paths=[Path(__file__).parent/n for n in ['__init__.py','common.py','data.py','models.py','train.py','smoke.py']]
    save_json(out/'implementation_lock.json',{str(p):digest(p) for p in paths})
