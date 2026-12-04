"""Summarize observed timers for short/long milestones and all source-side selections."""
import json
import pandas as pd
from src.scripts.indy_code_teacher.spec import *

def run(a):
    out=a.out
    fit=pd.read_csv(out/'fit_costs.csv');bud=pd.read_csv(out/'label_budget.csv').fillna({'session':''})
    source_selection=pd.read_csv(out/'validation_scores.csv')
    rows=[]
    for (b,z,k,s),group in bud.groupby(['branch','seed','stage','session'],dropna=False):
        root=modelroot(out,b,z)
        path=root/'teachers'/s/k if s else root/k
        events=[json.loads(x) for x in (path/'attempts.jsonl').read_text().splitlines()]
        # Commit timers are cumulative within each attempt, including teacher candidate evaluations.
        segments=[];records={}
        for e in events:
            if e['action']=='start':
                segments.append(dict(previous=0.,resume=e['resume']))
            if e['action']=='commit':
                seg=segments[-1];delta=e['elapsed']-seg['previous'];seg['previous']=e['elapsed']
                records[(e['first'],e['last'])]=delta
        for r in group.itertuples():
            secs=sum(v for (first,last),v in records.items() if last<=r.step)
            rows.append(dict(branch=b,seed=z,trajectory=k,session=s,role=r.role,milestone=r.step,
                elapsed_committed_s=secs,real_update_exposures=int(r.real),soft_update_exposures=int(r.soft),
                local_selection_score_exposures=int(r.local_selection_evaluation),speed_unique_labels=int(r.unique)))
    dest=out/'delivery';dest.mkdir(exist_ok=True)
    table(dest/'milestone_costs.csv',rows)
    ops=[]
    for (b,z,c),v in source_selection.groupby(['branch','seed','model']):
        ops.append(dict(branch=b,seed=z,model=c,score_only_exposures=int(v.n.sum()),dates=v.date.nunique(),updates=0))
    table(dest/'candidate_selection_exposures.csv',ops)
    nr=pd.DataFrame(rows);native={}
    for (b,z),grp in nr.groupby(['branch','seed']):
        a0=grp[grp.session.eq('')]
        cost={(r.trajectory,r.milestone):r.elapsed_committed_s for r in a0.itertuples()}
        teachers=grp[grp.session.ne('')&grp.role.eq('train')].elapsed_committed_s.sum()
        for c in (*CONDITIONS,*SHARED,*STATIC,*DIRECT):
            k,n=c.rsplit('-',1);n=int(n)
            share=(cost['BASE',2000]+cost['F0',1000]) if k.startswith(('C-','S-')) else cost['BASE',2000] if k.startswith('I-') else 0.
            teacher_s=teachers if 'KD' in k else 0.
            native[b,z,c]=dict(branch=b,seed=z,model=c,own_trajectory_s=cost[k,n],shared_base_warm_s=share,
                                shared_source_teacher_fit_and_local_select_s=teacher_s,
                                total_fit_and_local_select_s=share+teacher_s+cost[k,n])
    table(dest/'single_candidate_costs.csv',native.values())
    procs=pd.DataFrame([json.loads(x) for x in (out/'queue/processes.jsonl').read_text().splitlines()])
    exits=procs[procs.action.eq('exit')];gpu=exits[exits.uuid.fillna('').ne('')]
    confirmed(dest/'resource_summary.json',dict(gpu_process_seconds=float(gpu.seconds.sum()),gpu_process_count=len(gpu),
        gpu_uuids=sorted(gpu.uuid.unique()),retry_updates=int(fit.excess_attempt_steps.sum()),exit_codes=gpu.exit_code.value_counts().to_dict(),
        cost_unit='elapsed seconds on an allocated GPU including I/O and CPU dispatch',
        soft_target_cache='cache construction is part of train worker time, outside fit trajectory timers',
        local_score_timing='teacher trajectory timer includes its repeated local candidate evaluation; label evaluations counted separately',
        validation_scoring_exposures=int(sum(r['score_only_exposures'] for r in ops)),validation_score_updates=0))
    print('single candidates and milestone costs:',len(native),len(rows))

if __name__=='__main__':run(args(__doc__))
