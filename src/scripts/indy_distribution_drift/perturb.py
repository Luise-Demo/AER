"""Nested event thinning on selected source dates and locked, gradient-free GPU forwards."""
import time
from types import SimpleNamespace
import torch
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from src.scripts.indy_context_calibration.common import cuda,resources
from src.body.models.reaching_context_adaptation import moments
from src.scripts.indy_context_calibration.data import WindowData
from src.scripts.indy_code_teacher.engine import new_base,load_step
from src.scripts.indy_code_teacher.predict import eval_plain
from src.scripts.indy_code_teacher.train import scale
from src.scripts.indy_code_teacher.spec import modelroot
from src.scripts.indy_context_calibration.score import independent
from .archive import grid_for,manifest,truth
from .source import load_ref
from .core import *

def marked(ref,idx):
    ok=ref['A']['elig']&ref['B']['elig'];layer=groups(ref['B']['rate'],ok)
    rng=np.random.default_rng(np.random.SeedSequence([SEED+1,idx,42]))
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(layer==k),6,replace=False) for k in range(4)]))

def uniforms(events,mask,sidx,rep):
    draws={}
    for i in mask:
        rng=np.random.default_rng(np.random.SeedSequence([SEED+1,sidx,rep,int(i)]))
        for w in ['A','B']:draws[w,i]=rng.random(len(events[w][i]))
    return draws

def thin(events,draw,w,p):
    return [v[draw[w,i]<p] if (w,i) in draw else v for i,v in enumerate(events[w])]

def check_replay(pred,old,y):
    np.testing.assert_allclose(pred,old,atol=.001,rtol=1e-5)
    delta=abs(independent(y,pred)['r2_mean']-independent(y,old)['r2_mean'])
    assert delta<=1e-5
    return float(np.max(abs(pred-old))),delta

@torch.inference_mode()
def run(a):
    out=a.out;dev=cuda(True);cfg=read(out/'config.json')
    verify(out/'perturbation_source_lock.json')
    dest=out/'perturb';dest.mkdir(exist_ok=True);beg=time.perf_counter()
    models={}
    for b in ['B19','B1']:
        for z in range(3):
            rt=modelroot(H,b,z);m=new_base(z,dev);rec=load_step(m,rt/'BASE',2000,dev)
            m.eval().requires_grad_(False)
            models[b,z]=(m,scale(read(rt/'scale.json'),dev),rec['weights_sha256'])
    rows=[];stats=[];checks=[]
    for idx,s in enumerate(cfg['perturb_sessions']):
        ref,_,_=load_ref(out,day(s));mask=marked(ref,idx);mask96=np.isin(np.arange(96),mask)
        es={w:streams(out,s,w,'source_thinning') for w in ['A','B']}
        t0=meta(s)[0];_,g,keep=grid_for(s);assert keep.all();ends=g['endpoints_s'];y=truth(out,s,ends,'thin_score')
        ti=np.rint((ends-t0)/.004).astype(int);first=ti[0]-99;ticks=np.arange(first,ti[-1]+1);ct=t0+ticks*4/1000
        archived=load_np(H/'cache'/s/'prefix60.npz')['counts'];d0=load_np(H/'cache'/s/'late.npz')
        own0=SimpleNamespace(chunks=tuple(torch.from_numpy(archived).to(dev).unbind()))
        mm0,sd0=moments(own0)
        baseline={}
        for rep in range(16):
            u=uniforms(es,mask,idx,rep)
            for p in ([1.,.75,.5] if rep==0 else [.75,.5]):
                key=f'r{rep:02}_p{int(p*100):03}';stem=dest/s/key;stem.mkdir(parents=True,exist_ok=True)
                outdict={};rr={}
                for w in ['A','B']:
                    events=thin(es,u,w,p);start=bounds(s,w)[0];x=diag_bins(events,start)
                    v=summary(x,np.array(list(map(len,events))));rr[w]=v
                    L=drop(ref[w]['rate'],v['rate']);elig=ref[w]['elig'];flag=v['rate']<=.5*ref[w]['rate']
                    rank=rankdata(-L[elig],method='average');known=mask96[elig];dist,n=rms(v['shrunk'],ref[w]['corr'])
                    stats.append(dict(session=s,date=day(s),repeat=rep,p=p,window=w,known_channels=json.dumps((mask+1).tolist()),eligible=int(elig.sum()),
                        affected_mean_L=L[mask].mean(),unaffected_mean_L=L[elig&~mask96].mean(),severity=np.maximum(L[elig],0).mean(),alert_count=flag[elig].sum(),
                        mean_affected_rank=rank[known].mean(),average_precision=average_precision_score(known,L[elig]),corr_rms=dist,pairs=n,
                        **confusion(flag[elig],known)))
                    outdict.update({w+'_bins':x,w+'_rate':v['rate'],w+'_L':L,w+'_corr':v['shrunk'],w+'_event_hashes':np.array([arrhash(e) for e in events])})
                    if w=='A':chunk=chunk_counts(events,start);ctx=SimpleNamespace(chunks=tuple(torch.from_numpy(chunk).to(dev).unbind()))
                    else:counts=count_events(tuple(events),ct,TC)
                mean,std=moments(ctx);d=WindowData(torch.from_numpy(counts).to(dev),torch.as_tensor(ti-first,device=dev),None)
                if p==1:
                    np.testing.assert_array_equal(chunk,archived);np.testing.assert_array_equal(counts,d0['counts']);np.testing.assert_array_equal(ti-first,d0['indices'])
                    assert torch.equal(mean,mm0) and torch.equal(std,sd0)
                outdict.update(mean=mean.cpu().numpy(),std=std.cpu().numpy(),selected=mask+1,ends=ends)
                for (b,z),(m,(ym,ys),h) in models.items():
                    pr=eval_plain(m,d,SimpleNamespace(mean=mean,std=std),ym,ys);metric=independent(y,pr)
                    if p==1:
                        df=manifest(False);q=df[(df.session==s)&(df.branch==b)&(df.seed==z)&(df.model=='MOM')&(df.condition=='day')]
                        assert len(q)==1 and q.iloc[0].weights_sha256==h
                        with np.load(ROOT/q.iloc[0].file) as f:old=f[q.iloc[0]['array']]
                        e,de=check_replay(pr,old,y);baseline[b,z]=metric
                        checks.append(dict(session=s,branch=b,seed=z,counts_equal=True,moments_equal=True,max_mm_s=e,abs_mean_r2=de))
                    outdict[f'{b}_seed{z}']=pr
                    rows.append(dict(session=s,date=day(s),repeat=rep,p=p,branch=b,seed=z,weights_hash=h,prediction_hash=arrhash(pr),n=len(y),
                        r2_change=metric['r2_mean']-baseline[b,z]['r2_mean'],rmse_change=metric['rmse_mm_s']-baseline[b,z]['rmse_mm_s'],**metric))
                save_np(stem/'arrays.npz',**outdict)
        print('completed source thinning and model replay',s,flush=True)
    frame(dest/'decoder.csv',rows);frame(dest/'detection.csv',stats);frame(dest/'p1_replay.csv',checks)
    write_json(dest/'complete.json',dict(status='passed',prediction_records=len(rows),p1_replays=len(checks),train_updates=0,target_updates=0,cost=resources(beg)))
if __name__=='__main__':run(args(__doc__))
