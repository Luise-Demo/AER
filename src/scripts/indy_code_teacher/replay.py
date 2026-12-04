"""Reload saved weights and replay independent reset windows for real test recordings."""
import time
import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.data.reaching_aer_benchmark.contracts import AccessLedger
from src.scripts.indy_context_calibration.common import cuda,resources
from .predict import models,part_files,day_average
from .train import scale
from .access import context
from .engine import plain
from .spec import *

@torch.no_grad()
def run(a):
    dev=cuda(True);out=a.out;verify(out/'predictions_sealed.json');root=modelroot(out,a.branch,a.seed)
    dest=out/'replay'/a.branch/f'seed{a.seed}';dest.mkdir(parents=True,exist_ok=True);log=dest/'access.jsonl';start=time.perf_counter()
    m,receipts,stats=models(out,a.branch,a.seed,dev);ym,ys=scale(stats,dev);coord=read(root/'coordinate.json')
    s=members(out,'test')[a.seed*4+(a.branch=='B19')];don=read(out/'donors.json')[s]['nearest']
    chosen=read(out/'selection.json')['selected'][a.branch]
    ref=context(out,FIRST,32,dev,log);target=context(out,s,60,dev,log);other=context(out,don,60,dev,log)
    f=m['F0'];r=f.features(ref,FIRST,coord['base']);receiver=f.features(target,s,coord['base']);donor=f.features(other,don,coord['base'])
    file,side=part_files(out,'test',a.branch,a.seed,s);rows={(v['model'],v['condition']):v for v in read(side)['rows']}
    with np.load(out/'grids'/s/'test.npz') as g,np.load(file) as preds:
        ends=g['endpoints_s'];ix=np.linspace(len(ends)-1,0,19,dtype=int)
        reader=NeuralReader(dataset(s),TC,AccessLedger(log,{s:'test'},'independent_neural_replay'))
        x=torch.from_numpy(reader.windows(ends[ix],allowed=tuple(g['bounds_s']))).to(dev)
        checks=[]
        for c,k in [('MOM','day'),(chosen['kd'],'day'),(chosen['kd'],'nearest'),(chosen['mse'],'zero'),(chosen['static'],'day'),(chosen['direct'],'day')]:
            model=m[c];row=rows[c,k];assert row['weights_sha256']==receipts[c]['weights_sha256']
            if c in ('MOM',*DIRECT):z=plain(model,x,receiver.mean,receiver.std)
            else:
                state=model.state(r,receiver)
                if k=='nearest':state=model.intervene(state,code=model.state(r,donor).a_e)
                if k=='zero':state=model.intervene(state,code=torch.zeros_like(state.a_e))
                assert arrhash(state.a_e.cpu().numpy())==row['code_sha256']
                z=model.predict(x,state)
            actual=(z*ys+ym).cpu().numpy();saved=preds[row['array']][ix]
            np.testing.assert_allclose(actual,saved,atol=.001,rtol=1e-5)
            checks.append(dict(model=c,condition=k,maximum_error=float(abs(actual-saved).max()),weights_sha256=row['weights_sha256']))
    write_json(dest/'verified.json',dict(session=s,indices=ix.tolist(),checks=checks,cost=resources(start)))
if __name__=='__main__':run(args(__doc__,coordinate))
