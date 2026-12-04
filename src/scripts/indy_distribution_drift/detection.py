"""Electrode- and date-level estimates using registered window-matched references."""
from scipy.stats import spearmanr
from .core import *
from .source import load_ref

def row_shift(x,r):
    mask=np.isfinite(x)&np.isfinite(r)&~np.eye(len(x),dtype=bool)
    n=mask.sum(1);ss=np.where(mask,(x-r)**2,0).sum(1)
    return np.sqrt(np.divide(ss,n,out=np.full(len(n),np.nan),where=n>0)),n

def persistence(out,s,window,obs,prev,sref,folder):
    A=obs['A'];target=obs[window];elig=sref['A']['elig']&sref[window]['elig'];r=sref[window]['rate']
    f=load_np(folder/(s+'_A_forecast.npz'));L=drop(r,target['rate']);flag=target['rate']<=.5*r
    curr=A['shrunk'];older=prev['shrunk'];tc=target['shrunk'];mask=np.isfinite(curr)&np.isfinite(older)&np.isfinite(tc)
    delta=curr-sref['A']['corr'];other=tc-sref[window]['corr']
    drows=[]
    for policy,mat in [('CURRENT-A',curr),('LAST-A',older)]:
        name='current' if policy=='CURRENT-A' else 'previous';lc=f[name+'_A_L'];pc=f[name+'_A_alert']
        md,n=rms(mat,tc,mask)
        old_delta=mat-sref['A']['corr']
        shared=UPPER&np.isfinite(delta)&np.isfinite(older-sref['A']['corr'])&np.isfinite(other)
        x=old_delta[shared];y=other[shared];den=np.linalg.norm(x)*np.linalg.norm(y)
        drows.append(dict(session=s,date=day(s),role=roster()[s],target=window,policy=policy,eligible=elig.sum(),
            L_mae=abs(L[elig]-lc[elig]).mean(),mae_B_or_T_referenced_to_A=abs(drop(sref['A']['rate'],target['rate'])[elig]-lc[elig]).mean(),
            corr_rms=md,pair_n=n,pair_coverage=n/4560,pair_mask_hash=arrhash((mask&UPPER).astype('uint8')),
            change_cosine=float(x@y/den) if den else np.nan,cosine_pairs=int(shared.sum()),**confusion(pc[elig],flag[elig])))
    return drows

def tables(a):
    out=a.out;erows=[];summ=[];resid=[];preds=[];nullzero=[]
    for s in sessions():
        role=roster()[s];name=day(s) if role=='train' else 'fixed'
        ref,layer,threshold=load_ref(out,name)
        obs={w:obtain(out,s,w) for w in WINDOWS}
        for w,v in obs.items():
            rr=ref[w]['rate'];elig=ref[w]['elig'];rate=v['rate'];L=drop(rr,rate);rowdist,npairs=row_shift(v['shrunk'],ref[w]['corr'])
            ar=dict(session=s,date=day(s),role=role,window=w,reference=name)
            for i,id in enumerate(M1):
                erows.append(dict(**ar,electrode=id,events=v['events'][i],endpoint_s=v['bounds'][1],effective_s=60,rate_hz=rate[i],tail_events=v['tail'][i],
                    zero_fraction=v['zero'][i],longest_zero_s=v['longest'][i],ref_hz=rr[i],L=L[i],eligible=elig[i],sparse=rate[i]<=.5*rr[i],
                    increase=rate[i]>rr[i],decrease=rate[i]<rr[i],double_rate=rate[i]>=2*rr[i] if rr[i]>0 else None,
                    silent=rate[i]==0,constant_bins=not np.isfinite(v['corr'][i,i]),corr_row_rms=rowdist[i],row_pairs=npairs[i],
                    corr_reason='' if npairs[i] else 'constant channel or no common defined partner',ac1=v['autocorr'][0,i],ac2=v['autocorr'][1,i],ac4=v['autocorr'][2,i]))
            for label,mask in [('all96',np.ones(96,bool)),('eligible',elig)]:
                md,n=rms(v['shrunk'],ref[w]['corr'])
                summ.append(dict(**ar,set=label,**rate_metrics(rr,rate,mask),n_increased=int((rate[mask]>rr[mask]).sum()),
                    n_decreased=int((rate[mask]<rr[mask]).sum()),n_silent=int((rate[mask]==0).sum()),mean_increase_log=np.maximum(-L[mask],0).mean(),
                    corr_rms_all_valid_pairs=md,corr_pairs=n,corr_coverage=n/4560))
                rho=float(spearmanr(rate[mask],v['zero'][mask]).statistic)
                nullzero.append(dict(**ar,set=label,spearman_rate_zero_fraction=rho,mean_observed_zero=v['zero'][mask].mean(),
                    mean_poisson_zero=np.exp(-rate[mask]*.028).mean(),abs_zero_minus_poisson=np.abs(v['zero'][mask]-np.exp(-rate[mask]*.028)).mean()))
        m,sd=residual(obs['A'],obs['B'])
        for i,id in enumerate(M1):
            k=layer[i]
            resid.append(dict(session=s,date=day(s),role=role,electrode=id,source_rate_layer=k,eligible=ref['A']['elig'][i]&ref['B']['elig'][i],
                A_raw_sd=obs['A']['slide_std'][i],B_raw_sd=obs['B']['slide_std'][i],A_constant=obs['A']['slide_std'][i]<1e-8,B_constant=obs['B']['slide_std'][i]<1e-8,
                B_standardized_mean=m[i],B_standardized_sd=sd[i],position=abs(m[i]),scale=abs(sd[i]-1),position_q95=threshold[0,k],scale_q95=threshold[1,k],
                position_exceeds=abs(m[i])>threshold[0,k],scale_exceeds=abs(sd[i]-1)>threshold[1,k]))
        if role!='train':
            folder=out/'days'/day(s);previous=read(folder/'preopen.json')['previous_A']
            before=obtain(out,previous,'A')
            for w in ['B','T']:preds.extend(persistence(out,s,w,obs,before,ref,folder))
    frame(out/'electrodes.csv',erows);frame(out/'window_summaries.csv',summ);frame(out/'residual_electrodes.csv',resid)
    rd=pd.DataFrame(resid);rr=[]
    for (s,d,r),g in rd.groupby(['session','date','role']):
        for name,z in [('all96',g),('eligible',g[g.eligible])]:
            rr.append(dict(session=s,date=d,role=r,set=name,n=len(z),position_exceeds=z.position_exceeds.sum(),scale_exceeds=z.scale_exceeds.sum(),
                  mean_position=z.position.mean(),mean_scale=z.scale.mean(),A_constant=z.A_constant.sum(),B_constant=z.B_constant.sum()))
    frame(out/'residual_counts.csv',rr);frame(out/'prefix_persistence.csv',preds);frame(out/'rate_zero_relation.csv',nullzero)

def history_tables(a):
    out=a.out;ref,_,_=load_ref(out,'fixed');elig=ref['B']['elig'];rows=[];detail=[];access=[]
    for role in ['validation','test']:
        for d in dates(sessions(role)):
            p=out/'days'/d;before=read(p/'preopen.json');after=read(p/'after_A.json');release=read(p/'released.json')
            B=load_np(p/'B_summary.npz');f=load_np(p/'history_predictions.npz');y=B['L'];flag=B['flag']
            raw_metrics=rate_metrics(ref['B']['rate'],B['rate'],elig)
            for k,ds in before['histories'].items():
                lc=f[k+'_L'];prob=f[k+'_prob'];direct=f[k+'_direct'];arm=dict(date=d,role=role,policy=k,recent=before['previous_date'],
                    gap_days=before['days_since'],history_dates='|'.join(ds),available_days=before['available_days'],n=elig.sum(),L_mae=abs(lc[elig]-y[elig]).mean(),
                    brier=np.square(prob[elig]-flag[elig]).mean(),occurrence=flag[elig].mean(),mean_probability=prob[elig].mean(),
                    electrode_implied_severity=np.maximum(lc[elig],0).mean(),electrode_implied_expected_count=prob[elig].sum())
                for name,v in zip(['count','fraction','severity'],direct):
                    arm[name+'_pred']=v;arm[name+'_true']=raw_metrics[name];arm[name+'_ae']=abs(v-raw_metrics[name])
                rows.append(arm)
                for i,e in enumerate(M1):
                    detail.append(dict(date=d,role=role,policy=k,electrode=e,eligible=elig[i],L_pred=lc[i],L_true=y[i],L_abs_error=abs(lc[i]-y[i]),
                        probability=prob[i],sparse_true=flag[i],brier=(prob[i]-flag[i])**2))
            access.append(dict(date=d,role=role,previous_date=before['previous_date'],gap_days=before['days_since'],available=before['available_days'],
                preopen_at=before['timestamp'],A_committed_at=after['timestamp'],B_released_at=release['timestamp'],sessions='|'.join(release['sessions']),
                recent_three='|'.join(before['histories']['LAST3']),input_dates='|'.join(before['histories']['ALLPAST']),
                A_intervals=json.dumps({s:r['A_bounds'] for s,r in after['receivers'].items()}),B_intervals=json.dumps(release['B_bounds'])))
    frame(out/'history_dates.csv',rows);frame(out/'history_electrodes.csv',detail);frame(out/'access/chronology.csv',access)
    df=pd.DataFrame(rows);measures=['L_mae','count_ae','fraction_ae','severity_ae','brier']
    comp=[]
    for role,g in df.groupby('role'):
        for k,arm in g.groupby('policy'):
            left=arm.set_index('date').sort_index()
            for metric in measures:
                dic=dict(role=role,policy=k,metric=metric,mean=left[metric].mean())
                for base in ['FIX16','LAST1']:
                    v=g[g.policy==base].set_index('date').sort_index()[metric]-left[metric]
                    dic[base+'_improvement']=v.mean();dic[base+'_improved_days']=(v>0).sum()
                comp.append(dic)
    frame(out/'history_summary.csv',comp)

def permute_history(L, flags, layer, rng):
    """A single date mapping applies to both arrays and all rolling uses of that date."""
    n, channels=L.shape
    ix=np.broadcast_to(np.arange(channels),(n,channels)).copy()
    for k in np.unique(layer):
        pos=np.flatnonzero(layer==k)
        ix[:,pos]=pos[np.argsort(rng.random((n,len(pos))),axis=1)]
    return np.take_along_axis(L,ix,axis=1),np.take_along_axis(flags,ix,axis=1),ix

def permutation(a):
    out=a.out;ref,_,_=load_ref(out,'fixed');ok=ref['B']['elig'];rr=ref['B']['rate'];layer=groups(rr,ok)
    ds=dates(sessions());targets=dates(sessions('test'));raw={}
    tr=sessions('train')
    for d in ds:
        if d in dates(tr):raw[d]=np.mean([obtain(out,s,'B')['rate'] for s in tr if day(s)==d],axis=0)
        else:raw[d]=load_np(out/'days'/d/'B_summary.npz')['rate']
    L=np.stack([drop(rr,raw[d]) for d in ds]);flag=np.stack([raw[d]<=.5*rr for d in ds]);R=2000
    recent=np.array([[ds.index(h) for h in read(out/'days'/d/'preopen.json')['histories']['LAST3']] for d in targets])
    ids=np.array([ds.index(d) for d in targets]);rng=np.random.default_rng(SEED);null=np.empty((R,len(targets)));brier=np.empty_like(null)
    all_maps=np.empty((R,len(ds),96),np.uint8)
    for rep in range(R):
        l,fl,ix=permute_history(L,flag,layer,rng)
        assert np.array_equal(fl[:,ok].sum(1),flag[:,ok].sum(1))
        null[rep]=np.abs(np.median(l[recent],axis=1)[:,ok]-L[ids][:,ok]).mean(1)
        brier[rep]=np.square(fl[recent].mean(1)[:,ok]-flag[ids][:,ok]).mean(1);all_maps[rep]=ix
    real=np.abs(np.median(L[recent],axis=1)[:,ok]-L[ids][:,ok]).mean(1)
    h=pd.read_csv(out/'history_dates.csv');np.testing.assert_allclose(real,h[(h.role=='test')&(h.policy=='LAST3')].sort_values('date').L_mae,atol=1e-12)
    save_np(out/'permutation.npz',dates=targets,source_dates=ds,maps=all_maps,layer=layer,history_indices=recent,null_mae=null,null_brier=brier,real=real,seed=SEED)
    frame(out/'permutation_distribution.csv',pd.DataFrame(dict(repeat=np.arange(R),MAE=null.mean(1),brier=brier.mean(1))))
    write_json(out/'permutation.json',dict(repeats=R,seed=SEED,real_mae=real.mean(),null_mae=null.mean(),
        null_q025_q975=np.quantile(null.mean(1),[.025,.975]).tolist(),p=(1+int((null.mean(1)<=real.mean()).sum()))/(R+1),eligible=int(ok.sum())))
