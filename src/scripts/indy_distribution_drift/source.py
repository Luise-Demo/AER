from .core import *
from .archive import score_session
from .behavior import movement_grid

def ref_save(out,name,bank,ss):
    ref=reference(bank,ss);layer,t=natural_thresholds(bank,ss,ref)
    fields={w+'_'+k:v for w,item in ref.items() for k,v in item.items()}
    save_np(out/'refs'/(name+'.npz'),**fields,layer=layer,threshold=t,input_dates=dates(ss))
    return ref

def load_ref(out,name):
    ar=load_np(out/'refs'/(name+'.npz'))
    return {w:{k:ar[w+'_'+k] for k in ('rate','elig','corr','ref_days')} for w in WINDOWS},ar['layer'],ar['threshold']

def run(a):
    out=a.out;cfg=read(out/'config.json');train=sessions('train')
    bank={s:{w:obtain(out,s,w) for w in WINDOWS} for s in train}
    # The fixed model is fitted only on date-level cross-fitted training features.
    ref_save(out,'fixed',bank,train);data=[]
    for d in dates(train):
        other=[s for s in train if day(s)!=d];ref=ref_save(out,d,bank,other)
        for s in [s for s in train if day(s)==d]:
            x=features(bank[s]['A'],ref);rows=pd.DataFrame(score_session(out,s))
            for b,group in rows.groupby('branch'):
                data.append(dict(date=d,session=s,branch=b,decline=x[0],corr_dist=x[1],rmse=group.rmse_mm_s.mean()))
    trainobs=pd.DataFrame(data).groupby(['branch','date'])[['decline','corr_dist','rmse']].mean().reset_index()
    frame(out/'risk_source_dates.csv',trainobs);models={}
    for b,g in trainobs.groupby('branch'):
        y=g.rmse.to_numpy();models[b]={'CONST':float(y.mean()),'RATE':ridge(g[['decline']].values,y),'RATE-CORR':ridge(g[['decline','corr_dist']].values,y)}
    motion=movement_grid(out,train)
    confirmed(out/'training.json',dict(source_dates=dates(train),models=models,movement=motion,role='train',finite_block_bins=36,coeff_shrink=ALPHA))
    print('source references, LODO features, motion grid and 16-date risks fitted',flush=True)
if __name__=='__main__':run(args(__doc__))
