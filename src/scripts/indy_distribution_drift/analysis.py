"""Post-seal independent scoring, descriptive associations and registered paired inference."""
from itertools import product
from scipy.stats import rankdata
from .core import *
from . import detection
from .archive import manifest, score_session, grid_for, actual_teacher_scores, independent

def csv(out,name):
    return pd.read_csv(out/name,dtype={'date':str})

@lru_cache(None)
def resamples(n):
    rng=np.random.default_rng(SEED+2)
    indices=[rng.integers(0,n,(10000,n))]
    for length in (2,3):
        starts=rng.integers(0,n-length+1,(10000,(n+length-1)//length))
        indices.append((starts[:,:,None]+np.arange(length)).reshape(10000,-1)[:,:n])
    return indices

def effects(x):
    x=np.asarray(x,float)
    if x.ndim!=1 or len(x)<3 or not np.isfinite(x).all():raise ValueError('Complete date pairs required')
    m=x.mean();lo=(x.sum()-x)/(len(x)-1)
    rec=dict(n=len(x),effect=m,improved=int((x>0).sum()),tied=int((x==0).sum()),loo_min=lo.min(),loo_max=lo.max())
    for k,ii in zip(('day','block2','block3'),resamples(len(x))):
        q=np.quantile(x[ii].mean(1),[.025,.975]);rec[k+'_low'],rec[k+'_high']=q
    return rec

def sign_probability(x):
    x=np.asarray(x);signs=np.array(list(product((-1,1),repeat=len(x))))
    return float(np.mean(np.abs(signs@x)>=abs(x.sum())-1e-12))

def holm(p):
    p=np.asarray(p);idx=np.argsort(p,kind='stable');adjusted=np.empty_like(p)
    adjusted[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
    return adjusted

def score_all(a):
    out=a.out;verify(out/'forecasts_sealed.json')
    for s in sessions('validation')+sessions('test'):
        score_session(out,s)
    scores=pd.concat([csv(out,'scores/'+s+'.csv') for s in sessions()],ignore_index=True)
    assert len(scores)==390 and not scores.duplicated(['session','branch','seed','model','condition']).any()
    assert (scores.groupby('session')[['n','truth_hash','endpoints_hash']].nunique()==1).all().all()
    endpoint=scores.drop_duplicates('session').groupby('role').n.sum().to_dict()
    assert endpoint==read(out/'config.json')['required_B'],endpoint
    scores['target_updates']=0
    frame(out/'frozen_scores.csv',scores)
    selected=read(H/'selection.json')['selected']
    kd=scores[(scores.role=='test')&(scores.model!='MOM')]
    assert all(b.model==selected[b.branch]['kd'] for b in kd.itertuples())
    kt=kd.pivot(index=['date','session','branch','seed','model'],columns='condition',values='r2_mean').reset_index()
    kt['day_minus_student_mean']=kt['day']-kt['student_mean'];frame(out/'kd_B.csv',kt)
    mom=scores[scores.model=='MOM']
    vals=['rmse_mm_s','r2_mean','r2_x','r2_y','velocity_var_x','velocity_var_y']
    per=mom.groupby(['role','date','session','branch'])[vals].mean().reset_index()
    frame(out/'mom_session_scores.csv',per)
    rows=[]
    for z in per[per.role!='train'].itertuples():
        p=out/'days'/z.date;d=read(p/'after_A.json')['receivers'][z.session]
        pred=d['risk'][z.branch]
        rows.append(dict(role=z.role,date=z.date,session=z.session,branch=z.branch,
                         decline=d['features'][0],corr_dist=d['features'][1],calendar_days=gap('20160407',z.date),
                         gap_days=read(p/'preopen.json')['days_since'],velocity_variance=(z.velocity_var_x+z.velocity_var_y)/2,
                         **{v:getattr(z,v) for v in vals},**pred))
    risk=pd.DataFrame(rows).groupby(['role','date','branch']).mean(numeric_only=True).reset_index()
    for model in ['CONST','RATE','RATE-CORR']:risk[model+'_ae']=abs(risk[model]-risk.rmse_mm_s)
    frame(out/'risk_dates.csv',risk)
    return risk

def partial(x,y,controls):
    u=rankdata(x);v=rankdata(y)
    if len(controls):
        z=np.column_stack([np.ones(len(x))]+[rankdata(c) for c in controls])
        u=u-z@np.linalg.lstsq(z,u,rcond=None)[0];v=v-z@np.linalg.lstsq(z,v,rcond=None)[0]
    return float(np.corrcoef(u,v)[0,1])

def associations(out,risk):
    rows=[];loo=[]
    for b,g in risk[risk.role=='test'].groupby('branch'):
        g=g.sort_values('date')
        cov=['calendar_days','gap_days','velocity_variance']
        for x in ['decline','corr_dist']:
            for controls in [[],*[ [c] for c in cov ],cov]:
                inp=lambda h:partial(h[x],h.rmse_mm_s,[h[c] for c in controls])
                vals=[]
                for d in g.date:
                    r=inp(g[g.date!=d]);vals.append(r)
                    loo.append(dict(branch=b,feature=x,adjust='|'.join(controls) or 'none',omitted_date=d,rho=r))
                rows.append(dict(branch=b,feature=x,adjust='|'.join(controls) or 'none',n=len(g),rho=inp(g),loo_min=min(vals),loo_max=max(vals)))
    frame(out/'risk_associations.csv',rows);frame(out/'risk_associations_loo.csv',loo)

def teachers(out):
    full=pd.read_csv(H/'source_teacher_cross.csv',dtype={'date':str});src=manifest(False)
    c=full[(full.role=='validation')&(full.stage=='late')&(full.model=='F0')&(full.condition=='cross')].copy()
    assert len(c)==456 and (c.donor.map(day)<c.date).all() and (c.target_updates==0).all()
    cc=[];picked=[]
    for s in sessions('validation'):
        dr=out/'days'/day(s);rec=read(dr/'after_A.json')['receivers'][s]['donors']
        gp,g,ix=grid_for(s);assert ix.all()
        y=load_np(H/'cache'/s/'late.npz')['y']
        for (b,z),v in c[c.session==s].groupby(['branch','seed']):
            sr=actual_teacher_scores(src,c,rec,s,b,z)
            with np.load(ROOT/sr['mean_file']) as ar:
                np.testing.assert_array_equal(ar['endpoints_s'],g['endpoints_s'])
                mean=independent(y,ar[sr['mean_array']])['r2_mean']
                assert abs(mean-sr['actual_mean'])<1e-12
                for _,r in v.iterrows():
                    assert r.file==sr['mean_file'] and r.grid_sha256==digest(gp)
                    measured=independent(y,ar[r['array']])['r2_mean']
                    assert abs(r.r2_mean-measured)<1e-12
                    cc.append(dict(session=s,date=day(s),branch=b,seed=z,donor=r.donor,A_L_distance=rec['distances'][r.donor],
                                r2_mean=measured,neural_selected=r.donor==rec['neural'],recent_selected=r.donor==rec['recent'],
                                array=r['array'],file=r.file,receiver_context=r.receiver_context,weight_sha=r.weights_sha256))
            picked.append(dict(date=day(s),session=s,branch=b,seed=z,neural_donor=rec['neural'],recent_donor=rec['recent'],
                               same=rec['neural']==rec['recent'],neural_minus_recent=sr['neural']-sr['recent'],
                               neural_minus_mean=sr['neural']-mean,recent_minus_mean=sr['recent']-mean,**sr))
    assert len(picked)==24
    frame(out/'teacher_candidates.csv',cc);frame(out/'teacher_scores.csv',picked)
    cols=['neural','recent','actual_mean','neural_minus_recent','neural_minus_mean','recent_minus_mean']
    td=pd.DataFrame(picked).groupby(['date','branch','neural_donor','recent_donor'])[cols].mean().reset_index()
    frame(out/'teacher_dates.csv',td)

def electrodes_by_date(out):
    e=csv(out,'electrodes.csv');e=e[e.role=='test'];rows=[];recurrent=[]
    for d,g in e.groupby('date'):
        data=g.pivot(index='electrode',columns='window',values=['eligible','sparse'])
        a,b,t=[data['sparse'][w]&data['eligible'][w] for w in WINDOWS]
        masks=dict(A=a,B=b,T=t,A_and_B=a&b,A_and_T=a&t,A_B_T=a&b&t,B_missed=b&~a)
        for k,m in masks.items():
            ids=data.index[m].tolist();rows.append(dict(date=d,which=k,count=len(ids),electrodes='|'.join(ids)))
            recurrent.extend(dict(date=d,electrode=i,which=k) for i in ids)
    frame(out/'alert_identities_by_date.csv',rows)
    rr=pd.DataFrame(recurrent).groupby(['electrode','which']).size().unstack(fill_value=0).reindex(M1,fill_value=0).reset_index()
    frame(out/'alert_recurrence.csv',rr)

def statistics(out,risk):
    td=dates(sessions('test'))
    p=csv(out,'prefix_persistence.csv');p=p[p.role=='test']
    h=csv(out,'history_dates.csv');h=h[h.role=='test']
    series=lambda g,arm,col:g[g.policy==arm].groupby('date')[col].mean().reindex(td)
    pre=lambda a,b,w,col:series(p[p.target==w],a,col)-series(p[p.target==w],b,col)
    hist=lambda a,b,col:series(h,a,col)-series(h,b,col)
    rg=risk[risk.role=='test'];r19=rg[rg.branch=='B19'].set_index('date').reindex(td)
    pm=load_np(out/'permutation.npz')
    assert list(pm['dates'])==td
    data=dict(prefix_current=pre('LAST-A','CURRENT-A','B','L_mae'),history_3_vs_fixed=hist('FIX16','LAST3','L_mae'),
        history_3_vs_last=hist('LAST1','LAST3','L_mae'),electrode_identity=pm['null_mae'].mean(0)-pm['real'],
        B19_corr_increment=r19.RATE_ae-r19['RATE-CORR_ae'])
    daily=pd.DataFrame(data,index=pd.Index(td,name='date'));frame(out/'primary_dates.csv',daily.reset_index())
    rows=[]
    for k in read(out/'config.json')['primary']:
        v=daily[k];pp=read(out/'permutation.json')['p'] if k=='electrode_identity' else sign_probability(v)
        rows.append(dict(comparison=k,unit='mm/s' if k=='B19_corr_increment' else 'log2 ratio',p_raw=pp,**effects(v)))
    pr=pd.DataFrame(rows);pr['p_holm']=holm(pr.p_raw);pr['supported']=(pr.day_low>0)&(pr.p_holm<.05)
    frame(out/'primary_statistics.csv',pr)
    sec=[];date_rows=[]
    def add(k,v,unit):
        for d,val in v.items():date_rows.append(dict(comparison=k,date=d,effect=val,unit=unit))
        sec.append(dict(comparison=k,unit=unit,**effects(v)))
    for w in ['B','T']:
        for metric in ['L_mae','mae_B_or_T_referenced_to_A','corr_rms','change_cosine']:
            sign=-1 if metric=='change_cosine' else 1
            add(f'{w}_current_vs_last_{metric}',sign*pre('LAST-A','CURRENT-A',w,metric),'cosine' if sign<0 else 'corr RMS' if metric=='corr_rms' else 'log2 ratio')
    for base in ['FIX16','LAST1']:
        for target in STRATEGIES:
            if base==target:continue
            for metric in ['L_mae','count_ae','fraction_ae','severity_ae','brier']:
                add(f'{target}_vs_{base}_{metric}',hist(base,target,metric),metric)
    for b,g in rg.groupby('branch'):
        g=g.set_index('date').reindex(td)
        for x,y in [('CONST','RATE'),('RATE','RATE-CORR'),('CONST','RATE-CORR')]:
            add(f'{b}_{y}_vs_{x}',g[x+'_ae']-g[y+'_ae'],'mm/s')
    kd=csv(out,'kd_B.csv')
    for b,g in kd.groupby('branch'):add(b+'_KD_day_vs_student_mean',g.groupby('date').day_minus_student_mean.mean(),'R2')
    ts=csv(out,'teacher_dates.csv')
    for b,g in ts.groupby('branch'):
        for k in ['neural_minus_recent','neural_minus_mean','recent_minus_mean']:add(b+'_teacher_'+k,g.set_index('date')[k],'R2')
    frame(out/'secondary_statistics.csv',sec);frame(out/'secondary_dates.csv',date_rows)

def run(a):
    verify(a.out/'forecasts_sealed.json')
    detection.tables(a);detection.history_tables(a);detection.permutation(a)
    risk=score_all(a);associations(a.out,risk);teachers(a.out);electrodes_by_date(a.out);statistics(a.out,risk)
    print('all chronological, independent and inferential tables written',flush=True)

if __name__=='__main__':run(args(__doc__))
