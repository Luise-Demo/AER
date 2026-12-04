"""Synchronous moving-block samples, and rate-loss envelopes on matched pairs."""
from .core import *
from .source import load_ref

def finite(a):
    out=a.out;rows=[];rng=np.random.default_rng(SEED+3)
    for s in sessions('train'):
        for w in WINDOWS:
            src=obtain(out,s,w);x=src['bins'];pairs=[];starts=[]
            for rep in range(64):
                i=block_ix(N,rng);j=block_ix(N,rng)
                c=shrink(corr(x[i]));d=shrink(corr(x[j]));dist,n=rms(c,d)
                mask=UPPER&np.isfinite(c)&np.isfinite(d);pairs.append(np.packbits(mask[UPPER]))
                starts.append([i[::36],j[::36]])
                rows.append(dict(session=s,date=day(s),window=w,repeat=rep,block_bins=36,bins=N,pairs=n,coverage=n/4560,
                                 distance=dist,mask_hash=arrhash(mask),source_constant_channels=int((~np.isfinite(np.diag(src['corr']))).sum())))
            save_np(out/'sampling'/s/(w+'.npz'),pair_masks=np.stack(pairs),block_starts=np.array(starts,dtype=np.int16),ordering=np.array('numpy.triu_indices(96,1)'))
    frame(out/'finite_sampling.csv',rows)
    print('synchronous source-only equal-length pairs',len(rows),flush=True)

def envelopes(a):
    out=a.out;cfg=read(out/'config.json');dest=out/'perturb';assert read(dest/'complete.json')['status']=='passed'
    rng=np.random.default_rng(SEED+4);comparisons=[];vals=[]
    target={s:{w:obtain(out,s,w) for w in ['A','B']} for s in sessions('test')}
    for src in cfg['perturb_sessions']:
        ref,_,_=load_ref(out,day(src));rr=ref['A']['rate'];elig=ref['A']['elig'];rc=ref['A']['corr']
        orig=load_np(dest/src/'r00_p100/arrays.npz')['A_bins'];sim=[]
        for rep in range(16):
            i=block_ix(N,rng);j=block_ix(N,rng);clean=shrink(corr(orig[i]))
            for p in [1.,.75,.5]:
                folder=dest/src/f'r{(0 if p==1 else rep):02}_p{int(p*100):03}'
                with np.load(folder/'arrays.npz') as f:x=f['A_bins'];rate=f['A_rate'];base=f['A_corr']
                # Full 60 s counts define severity; all covariance comparisons use 2142 equal-sized boxes.
                sref=shrink(corr(x[j]));sim.append((rep,p,clean,sref,base,rate))
        for s,obs in target.items():
            A,B=obs['A'],obs['B'];mask=UPPER&np.isfinite(rc)&np.isfinite(A['shrunk'])&np.isfinite(B['shrunk'])
            for _,_,c,d,e,_ in sim:mask&=np.isfinite(c)&np.isfinite(d)&np.isfinite(e)
            ar,n=rms(A['shrunk'],rc,mask);ab,_=rms(A['shrunk'],B['shrunk'],mask)
            natural=rate_metrics(rr,A['rate'],elig);null=[]
            for rep,p,c,d,base,rate in sim:
                value=rms(d,rc,mask)[0];local=rms(c,d,mask)[0];rs=rate_metrics(rr,rate,elig)
                null.append([value,local,rs['count'],rs['severity']])
                vals.append(dict(session=s,date=day(s),sim_source=src,repeat=rep,p=p,pairs=n,pair_mask_hash=arrhash(mask),
                    bootstrap_A_to_ref=value,raw_A_to_ref=rms(base,rc,mask)[0],independent_cleanA_to_thinA=local,sparse_count=rs['count'],severity=rs['severity']))
            z=np.array(null);lo=z.min(0);hi=z.max(0);q=np.quantile(z,[.025,.975],axis=0)
            comparisons.append(dict(session=s,date=day(s),sim_source=src,ref_excluded_date=day(src),pairs=n,coverage=n/4560,pair_mask_hash=arrhash(mask),
                prefix_ref_natural=ar,prefix_null_min=lo[0],prefix_null_max=hi[0],prefix_null_q025=q[0,0],prefix_null_q975=q[1,0],
                prefix_above_all=ar>hi[0],prefix_above_q975=ar>q[1,0],A_B_natural=ab,A_B_null_min=lo[1],A_B_null_max=hi[1],
                A_B_null_q025=q[0,1],A_B_null_q975=q[1,1],A_B_above_all=ab>hi[1],A_B_above_q975=ab>q[1,1],natural_count=natural['count'],
                count_min=lo[2],count_max=hi[2],natural_severity=natural['severity'],severity_min=lo[3],severity_max=hi[3],
                count_covered=lo[2]<=natural['count']<=hi[2],severity_covered=lo[3]<=natural['severity']<=hi[3]))
    frame(out/'natural_vs_simulated.csv',comparisons);frame(out/'matched_simulation_distribution.csv',vals)
if __name__=='__main__':
    a=args(__doc__,lambda p:p.add_argument('kind',choices=['finite','envelopes']))
    (finite if a.kind=='finite' else envelopes)(a)
