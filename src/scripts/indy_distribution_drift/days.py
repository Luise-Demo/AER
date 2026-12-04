"""Chronological receipts for history-only, prefix-only, B release and terminal observation."""
from .core import *
from .source import load_ref

def daily_observation(rates,ref):
    rate=np.mean(rates,axis=0)
    return rate,drop(ref,rate),rate<=ref*.5

def historical_forecast(raw_by_day,which,ref):
    rr=ref['B']['rate'];elig=ref['B']['elig'];result={}
    for k,ds in which.items():
        if not ds:raise ValueError('No earlier history')
        rates=np.stack([raw_by_day[d] for d in ds]);L=drop(rr,rates);flag=rates<=rr*.5
        counts=flag[:,elig].sum(1);m=np.maximum(L[:,elig],0).mean(1)
        result[k+'_L']=np.median(L,axis=0);result[k+'_prob']=flag.mean(0)
        result[k+'_direct']=np.array([np.median(counts),np.median(counts/elig.sum()),np.median(m)])
    return result

def donor_map(s,a,train_prefix,ref):
    elig=ref['A']['elig'];r=ref['A']['rate'];v=drop(r,a['rate']);pool=sorted(t for t in train_prefix if day(t)<day(s))
    dists={t:float(abs(v-drop(r,train_prefix[t]['rate']))[elig].mean()) for t in pool}
    return dict(neural=min(pool,key=lambda t:(dists[t],day(t),t)),recent=min(t for t in pool if day(t)==max(map(day,pool))),distances=dists)

def stage(a,role):
    out=a.out;train=sessions('train');trdays=dates(train);ref,_,_=load_ref(out,'fixed');risk=read(out/'training.json')['models']
    if role=='test':verify(out/'protocol_lock.json')
    source_a={s:obtain(out,s,'A') for s in train}
    raw={d:np.mean([obtain(out,s,'B')['rate'] for s in train if day(s)==d],axis=0) for d in trdays}
    if role=='test':
        for d in dates(sessions('validation')):
            folder=out/'days'/d
            assert read(folder/'released.json')['date']==d;raw[d]=load_np(folder/'B_summary.npz')['rate']
    for d in dates(sessions(role)):
        recvs=[s for s in sessions(role) if day(s)==d];folder=out/'days'/d;folder.mkdir(parents=True,exist_ok=True)
        which=hist_days(d,raw.keys(),trdays);near=which['LAST1'][0]
        if d=='20161014':assert len(raw)==20 and which['LAST3']==['20161007','20161011','20161013']
        prev=min(s for s in sessions() if day(s)==near)
        if (folder/'closed.json').exists():
            verify(folder/'closed.json');raw[d]=load_np(folder/'B_summary.npz')['rate'];continue
        preds=historical_forecast(raw,which,ref)
        if not (folder/'preopen.json').exists():
            save_np(folder/'history_predictions.npz',**preds)
            write_json(folder/'preopen.json',dict(date=d,role=role,receivers=recvs,histories=which,previous_date=near,previous_A=prev,
                days_since=gap(near,d),available_days=len(raw),prediction_sha=digest(folder/'history_predictions.npz'),timestamp=timestamp_now()))
        early=read(folder/'preopen.json');assert early['histories']==which and early['prediction_sha']==digest(folder/'history_predictions.npz')
        if not (folder/'after_A.json').exists():
            stage_A={}
            for s in recvs:
                a0=obtain(out,s,'A');x=features(a0,ref)
                models={b:{'CONST':m['CONST'],'RATE':apply_risk(m['RATE'],x[:1]),'RATE-CORR':apply_risk(m['RATE-CORR'],x)} for b,m in risk.items()}
                forecast=dict(current_A_L=drop(ref['A']['rate'],a0['rate']),current_A_alert=a0['rate']<=ref['A']['rate']*.5,
                    previous_A_L=drop(ref['A']['rate'],obtain(out,prev,'A')['rate']),previous_A_alert=obtain(out,prev,'A')['rate']<=ref['A']['rate']*.5)
                save_np(folder/(s+'_A_forecast.npz'),**forecast)
                stage_A[s]=dict(features=x.tolist(),risk=models,donors=donor_map(s,a0,source_a,ref) if role=='validation' else None,
                    A_sha=digest(out/'neural'/s/'A.npz'),forecast_sha=digest(folder/(s+'_A_forecast.npz')),A_bounds=bounds(s,'A'))
            write_json(folder/'after_A.json',dict(date=d,receivers=stage_A,preopen_sha=digest(folder/'preopen.json'),timestamp=timestamp_now()))
        if not (folder/'released.json').exists():
            obs=[obtain(out,s,'B') for s in recvs];rate,L,flag=daily_observation([o['rate'] for o in obs],ref['B']['rate'])
            save_np(folder/'B_summary.npz',rate=rate,L=L,flag=flag)
            write_json(folder/'released.json',dict(date=d,sessions=recvs,B_bounds={s:bounds(s,'B') for s in recvs},
                B_input_sha={s:digest(out/'neural'/s/'B.npz') for s in recvs},raw_summary_sha=digest(folder/'B_summary.npz'),
                after_A_sha=digest(folder/'after_A.json'),timestamp=timestamp_now()))
        for s in recvs:obtain(out,s,'T')
        files=list(folder.glob('*.json'))+list(folder.glob('*.npz'))+[out/'neural'/s/(w+'.npz') for s in recvs for w in WINDOWS]
        seal(folder/'closed.json',files,'chronological_day')
        raw[d]=load_np(folder/'B_summary.npz')['rate']
    if role=='test':seal(out/'forecasts_sealed.json',[out/'protocol_lock.json',*[out/'days'/d/'closed.json' for d in dates(sessions('validation')+sessions('test'))]],'deployment_forecasts')

def timestamp_now():
    from src.body.data.reaching_aer_benchmark.contracts import timestamp
    return timestamp()

if __name__=='__main__':
    a=args(__doc__,lambda p:p.add_argument('role',choices=['validation','test']));stage(a,a.role)
