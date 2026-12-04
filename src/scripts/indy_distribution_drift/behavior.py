"""Source-only motion grid and within-cell reweighting of simultaneous electrode counts."""
from .archive import truth
from src.scripts.indy_context_calibration.data import times,positions
from .core import *

def aligned(out,s):
    if roster()[s]=='test':raise PermissionError('Movement diagnostic is source-only')
    x=obtain(out,s,'B')['bins'];a,b=bounds(s,'B');ends=a+(np.arange(N)+1)*28/1000
    _,_,sp,ok=positions(times(s),ends)
    keep=ok&(sp[:,0]>=a)&(sp[:,1]<b);y=truth(out,s,ends[keep],'movement')
    save_np(out/'motion'/f'{s}.npz',index=np.flatnonzero(keep),velocity=y,endpoint=ends[keep])
    return x[keep],y

def movement_grid(out,train):
    speeds=[];weights=[]
    for d in dates(train):
        ss=[s for s in train if day(s)==d]
        for s in ss:
            _,v=aligned(out,s);speed=np.linalg.norm(v,axis=1);speeds.extend(speed)
            weights.extend(np.full(len(speed),1/(len(ss)*len(speed))))
    v=np.array(speeds);w=np.array(weights);rest=quantile(v,w,.2);active=v>rest
    return dict(rest=rest,active_split=quantile(v[active],w[active],.5),directions=8,min_bins=12)

def cell_ids(v,grid):
    speed=np.linalg.norm(v,axis=1);angle=np.mod(np.arctan2(v[:,1],v[:,0]),2*np.pi)
    return np.where(speed<=grid['rest'],0,1+8*(speed>grid['active_split']).astype(int)+np.floor(angle/(np.pi/4)).astype(int).clip(0,7))

def motion_pairs(a):
    out=a.out;grid=read(out/'training.json')['movement'];train=sessions('train');sources=train+sessions('validation')
    cache={}
    for s in sources:
        x=obtain(out,s,'B')['bins']
        if not (out/'motion'/f'{s}.npz').exists():aligned(out,s)
        ar=load_np(out/'motion'/f'{s}.npz');x=x[ar['index']];cells=cell_ids(ar['velocity'],grid)
        cache[s]=(x,cells,np.bincount(cells,minlength=17))
    rows=[]
    for s in sources:
        for t in train:
            if day(s)==day(t):continue
            common=(cache[s][2]>=grid['min_bins'])&(cache[t][2]>=grid['min_bins'])
            both=[]
            for sid in (s,t):
                x,ids,n=cache[sid];keep=common[ids]
                variants=[]
                for mode in ('raw','common','equal'):
                    w=np.ones(len(x)) if mode=='raw' else keep.astype(float) if mode=='common' else np.divide(keep,n[ids],dtype=float)
                    if w.sum()==0:raise ValueError('Empty common movement grid')
                    rate=(w/w.sum())@x/.028;variants.append((rate,shrink(corr(x,w))))
                both.append(variants)
            mask=np.logical_and.reduce([np.isfinite(m) for part in both for _,m in part]);refs=load_np(out/'refs'/('fixed.npz' if roster()[s]!='train' else day(s)+'.npz'))
            elig=refs['B_elig']
            for j,mode in enumerate(('raw','common','equal')):
                (sr,sc),(dr,dc)=both[0][j],both[1][j];dist,n=rms(sc,dc,mask)
                nr=int(cache[s][2][common].sum());nd=int(cache[t][2][common].sum())
                rows.append(dict(session=s,date=day(s),role=roster()[s],donor=t,donor_date=day(t),mode=mode,corr_rms=dist,pairs=n,
                    abs_log_rate=np.abs(drop(dr,sr)[elig]).mean(),mean_positive_L=np.maximum(drop(dr,sr)[elig],0).mean(),
                    common_cells=int(common.sum()),cell_ids=json.dumps(np.flatnonzero(common).tolist()),receiver_cell_bins=json.dumps(cache[s][2].tolist()),donor_cell_bins=json.dumps(cache[t][2].tolist()),
                    receiver_total=len(cache[s][0]),donor_total=len(cache[t][0]),receiver_common=nr,donor_common=nd,receiver_common_s=nr*.028,donor_common_s=nd*.028,
                    receiver_excluded_s=(len(cache[s][0])-nr)*.028,donor_excluded_s=(len(cache[t][0])-nd)*.028,receiver_coverage=nr/len(cache[s][0]),donor_coverage=nd/len(cache[t][0])))
    frame(out/'behavior_weighted_pairs.csv',rows)
    df=pd.DataFrame(rows);vals=['corr_rms','abs_log_rate','mean_positive_L','common_cells','receiver_coverage','donor_coverage']
    d=df.groupby(['role','date','session','mode','donor_date'])[vals].mean().groupby(['role','date','session','mode']).mean().groupby(['role','date','mode']).mean().reset_index()
    frame(out/'behavior_weighted_dates.csv',d)
if __name__=='__main__':motion_pairs(args(__doc__))
