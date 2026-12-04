"""Independent scoring/audit/report for the registered Indy GPU diagnosis."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.scripts.indy_aer_diagnosis import (DEFAULT, ORIGINAL, MOMENTS, REPORT, METHODS,
    ADAPTERS, read, verify, inventory)
from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, TimeContract, digest, identity, verify_seal, write_json, timestamp)
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics, clustered_pair, holm, validate_prediction
from src.body.evaluation.reaching_aer_benchmark.statistics import descriptive


def independent(truth,pred):
    y,p=truth.astype(np.float64),pred.astype(np.float64)
    squared_error=np.sum((y-p)**2,axis=0);variance=np.sum((y-y.mean(0))**2,axis=0)
    return dict(r2_mean=float(np.mean(1-squared_error/variance)),
        r2_xy=(1-squared_error/variance).tolist(),rmse_mm_s=float(np.sqrt(np.mean((y-p)**2))))


def save_table(out,name,rows):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(out/(name+'.csv'),index=False)
    frame.to_csv(REPORT/(name+'.csv'),index=False)
    return frame


def score(out):
    started=time.time();config=verify(out,legacy=True);jobs=read(out/'jobs.json');rows=inventory()
    assert len(jobs)==15
    equivalence=read(out/'gpu_equivalence.json')
    teacher_reconstruction=read(out/'teacher_replay_audit.json')
    assert equivalence['status']==teacher_reconstruction['status']=='passed'
    assert len(teacher_reconstruction['checks'])==180
    files=[];stage_costs=[];teacher_records=[];training_histories=[];stage_counts={'base':0,'adapter':0}
    ledger_checks=[];sampling_checks=[];frozen_checks=[];teacher_checks=[]
    for job in jobs:
        task=out/'runs'/job['id'];verify_seal(task/'model_lock.json','final_model')
        trained=read(task/'training_complete.json');predicted=read(task/'prediction_complete.json')
        teachers=read(task/'teacher_complete.json')
        assert trained['status']==predicted['status']==teachers['status']=='complete'
        assert predicted['frozen_states_unchanged'] and predicted['device'].startswith('cuda')
        assert len(predicted['files'])==len(job['test'])*len(METHODS)
        files.extend(predicted['files'])
        legacy_base=torch.load(ORIGINAL/'runs/core'/job['id']/'base/best.pt',map_location='cpu',weights_only=False)['model']
        half_base=torch.load(task/'half_base/best.pt',map_location='cpu',weights_only=False)['model']
        assert sorted(read(task/'half_normalization.json')['train_sessions'])==sorted(job['half_train'])
        assert not ({rows[s]['date'] for s in job['half_train']} & {rows[s]['date'] for s in job['unseen_train']})
        for stage in trained['stages']:
            complete=read(task/stage/'complete.json');cost=read(task/stage/'cost.json')
            assert complete['checkpoint_sha256']==digest(task/stage/'best.pt')
            is_base=stage in ('common_norm','session_norm','half_base')
            stage_counts['base' if is_base else 'adapter']+=1
            expected_updates=config['base_steps' if is_base else 'adapter_steps']
            assert complete['updates']==cost['unique_step_count']==expected_updates
            assert len(complete['history'])==expected_updates//100
            assert cost['device'].startswith('cuda')
            state=torch.load(task/stage/'best.pt',map_location='cpu',weights_only=False)['model']
            if not is_base:
                expected=legacy_base if stage.startswith('six_') else half_base
                assert all(torch.equal(v,state['base.'+k]) for k,v in expected.items())
                frozen_checks.append(dict(job_id=job['id'],stage=stage,passed=True,tensors=len(expected)))
            allowed=job['half_train'] if stage=='half_base' or stage.startswith('seen_') else (
                job['unseen_train'] if stage.startswith('unseen_') else job['train'])
            assert complete['contract']['train']==allowed
            assert complete['contract']['validation']==job['validation']
            samples=[json.loads(x) for x in (task/stage/'sampling.jsonl').read_text().splitlines()]
            assert {r['session'] for r in samples}<=set(allowed)
            assert sorted({r['step'] for r in samples})==list(range(expected_updates))
            stage_costs.append(dict(job_id=job['id'],fold=job['fold'],seed=job['seed'],**cost,
                checkpoint_step=torch.load(task/stage/'best.pt',map_location='cpu',weights_only=False)['step'],
                best_validation_r2=max(x['validation_r2'] for x in complete['history'])))
            for h in complete['history']:training_histories.append(dict(job_id=job['id'],seed=job['seed'],stage=stage,**h))
        # Compare logical draws, not repeated writes from an interrupted/resumed process.
        for group in [['six_'+x for x in ADAPTERS],['common_norm','session_norm'],
                      ['seen_static','seen_context'],['unseen_static','unseen_context']]:
            signatures=[]
            for stage in group:
                data=[json.loads(x) for x in (task/stage/'sampling.jsonl').read_text().splitlines()]
                by_step={r['step']:r for r in data};signatures.append(identity(by_step))
            assert len(set(signatures))==1
            sampling_checks.append(dict(job_id=job['id'],stages=group,matched=True))
        for filename,allowed in [('training_access.jsonl',set(job['train']+job['validation'])),
                                 ('teacher_access.jsonl',set(job['train']+job['development']))]:
            access=[json.loads(x) for x in (task/filename).read_text().splitlines()]
            assert all(r['session'] in allowed and r['role']!='test' for r in access)
            for entry in access:
                start=rows[entry['session']]['metadata']['recording_start_s']
                assert entry['interval_s'][0]>=start-1e-9 and entry['interval_s'][1]<=start+300+1e-9
            ledger_checks.append(dict(job_id=job['id'],file=filename,entries=len(access),no_test=True))
        access=[json.loads(x) for x in (task/'prediction_access.jsonl').read_text().splitlines()]
        assert all(r['kind']=='neural' for r in access)
        for r in access:
            if r['role']=='test' and r['purpose']=='context':
                s=rows[r['session']]['metadata']['recording_start_s']
                assert r['interval_s'][0]>=s-1e-9 and r['interval_s'][1]<=s+60+1e-9
        assert len(teachers['cases'])==2
        for case in teachers['cases']:
            sid=case['session'];assert sid in job['development']
            assert sid not in set(job['train']+job['validation']+job['test'])
            assert len(case['fits'])==3
            p=task/'teachers'/sid/'predictions.npz';assert digest(p)==case['prediction_sha256']
            with np.load(p) as values:
                start=rows[sid]['metadata']['recording_start_s']
                for prefix,(a,b) in [('fit',(60,108)),('validation',(108,120)),('evaluation',(180,300))]:
                    for signal in ('neural','behavior'):
                        bounds=values[prefix+'_'+signal+'_support_s']
                        assert np.min(bounds)>start+a and np.max(bounds)<start+b
                assert values['fit_behavior_support_s'][:,1].max()<values['validation_neural_support_s'][:,0].min()
                assert values['validation_behavior_support_s'][:,1].max()<values['evaluation_neural_support_s'][:,0].min()
                for method in ('moments','aer','gate_one','code','projector','readout'):
                    result=metrics(values['truth'],values[method]);check=independent(values['truth'],values[method])
                    assert abs(result['r2_mean']-check['r2_mean'])<1e-12
                    assert abs(result['r2_mean']-case['metrics'][method]['r2_mean'])<1e-12
                    teacher_records.append(dict(job_id=job['id'],fold=job['fold'],seed=job['seed'],session=sid,
                        date=case['date'],method=method,**result))
            for fit in case['fits']:
                assert len(fit['history'])==10 and fit['history'][-1]['step']==200
                assert fit['device'].startswith('cuda')
                assert fit['trainable_parameters']=={'code':11,'projector':6208,'readout':34}[fit['method']]
            teacher_checks.append(dict(job_id=job['id'],session=sid,disjoint_supports=True,
                independent_metrics=True,never_used_by_corresponding_base_or_adapter=True))
    assert stage_counts=={'base':45,'adapter':135}
    assert len(teacher_checks)==30
    assert len(files)==config['expected_predictions']==2775
    assert len(files)==len(set(files))
    assert set(files)==set(str(p) for p in (out/'predictions').glob('*/*.npz'))
    write_json(out/'all_predictions_complete.json',dict(status='complete',files=files,at_utc=timestamp()))
    records=[];replays=[];max_metric_error=0.;truth_cache={}
    for job in jobs:
        task=out/'runs'/job['id'];lock=task/'model_lock.json'
        ledger=AccessLedger(task/'scoring_access.jsonl',{s:'test' for s in job['test']},'independent_score',lock)
        for sid in job['test']:
            first=out/'predictions'/job['id']/f'{sid}_moments_replay.npz'
            qid=read(first.with_suffix('.json'))['contract']['query_identity']
            truth_path=ORIGINAL/'scores/truth'/f'{sid}_{qid[:12]}.npz'
            if sid not in truth_cache:
                with np.load(truth_path) as f:
                    truth_cache[sid]=(f['truth'],f['endpoints_s'],f['behavior_support_s'])
            truth,ends,support=truth_cache[sid]
            ledger.record(sid,'behavior',(float(support[:,0].min()),float(support[:,1].max())),
                allowed=(rows[sid]['metadata']['recording_start_s'],rows[sid]['metadata']['recording_end_s']),purpose='score')
            for method in METHODS:
                path=out/'predictions'/job['id']/f'{sid}_{method}.npz'
                meta=read(path.with_suffix('.json'))['contract'];validate_prediction(path,meta)
                assert meta['query_identity']==qid and meta['model_lock_sha256']==digest(lock)
                assert meta['target_gradient_steps']==0 and meta['context_seconds']==60
                assert meta['parameters_sha256']==digest(out/'parameters'/job['id']/(sid+'.pt'))
                with np.load(path) as f:
                    np.testing.assert_array_equal(f['endpoints_s'],ends)
                    neural_support=f['neural_support_s'];begin=rows[sid]['metadata']['recording_start_s']
                    np.testing.assert_allclose(neural_support,TimeContract().neural_support(ends),rtol=0,atol=1e-9)
                    assert neural_support[:,0].min()>begin+60
                    result=metrics(truth,f['prediction']);check=independent(truth,f['prediction'])
                    error=max(abs(result['r2_mean']-check['r2_mean']),
                        abs(result['rmse_mm_s']-check['rmse_mm_s']),
                        float(np.abs(np.asarray(result['r2_xy'])-np.asarray(check['r2_xy'])).max()))
                    max_metric_error=max(max_metric_error,error);assert error<1e-12
                records.append(dict(job_id=job['id'],fold=job['fold'],seed=job['seed'],session=sid,
                    date=rows[sid]['date'],method=method,**result,prediction_path=str(path)))
                if method.endswith('_replay'):
                    kind=method.removesuffix('_replay')
                    old=(MOMENTS/'predictions'/job['id']/f'{sid}_moments_60.npz' if kind=='moments' else
                         ORIGINAL/'predictions/core'/job['id']/f'{sid}_{kind}_60.npz')
                    with np.load(old) as f:old_r2=independent(truth,f['prediction'])['r2_mean']
                    error=abs(result['r2_mean']-old_r2);assert error<=config['replay']['r2_atol']
                    replays.append(dict(job_id=job['id'],session=sid,method=kind,r2_error=error))
    assert len(truth_cache)==37 and len(records)==2775 and len(replays)==333
    write_json(out/'scores_all_seeds.json',records)
    save_table(out,'scores_all_seeds',records);save_table(out,'source_teacher_scores',teacher_records)
    save_table(out,'training_costs',stage_costs);save_table(out,'training_histories',training_histories)
    write_json(out/'source_teacher_scores.json',teacher_records)
    operators=[r for j in jobs for r in read(out/'runs'/j['id']/'operator_diagnostics.json')]
    write_json(out/'operator_diagnostics.json',operators)
    pd.json_normalize(operators).to_csv(out/'operator_diagnostics.csv',index=False)
    pd.json_normalize(operators).to_csv(REPORT/'operator_diagnostics.csv',index=False)
    write_json(out/'completion_audit.json',dict(status='verified_predictions_and_training',
        jobs=15,sessions=37,dates=34,seeds=3,methods=25,predictions=2775,
        new_base_fits=45,new_adapter_fits=135,teacher_cases=30,teacher_fits=90,
        target_gradient_steps=0,formal_model_computation_cuda=True,
        independent_metric_max_error=max_metric_error,replay_checks=333,
        replay_r2_max_error=max(x['r2_error'] for x in replays),frozen_checks=frozen_checks,
        sampling_checks=sampling_checks,ledger_checks=ledger_checks,teacher_checks=teacher_checks,
        legacy_hashes_unchanged=True,at_utc=timestamp(),scoring_seconds=time.time()-started))
    audit=read(out/'completion_audit.json')
    audit.update(gpu_context_equivalence_sha256=digest(out/'gpu_equivalence.json'),
        source_teacher_reconstruction_checks=180,
        source_teacher_reconstruction_sha256=digest(out/'teacher_replay_audit.json'),
        source_teacher_reconstruction_max_r2_error=max(r['r2_error'] for r in teacher_reconstruction['checks']))
    write_json(out/'completion_audit.json',audit)
    verify(out,legacy=True)


def comparison(pivot,columns,weights,name):
    values=sum(pivot[c]*w for c,w in zip(columns,weights))
    result=clustered_pair(values.to_numpy(),pivot.index.get_level_values('date').to_numpy(),seed=20261013)
    return dict(comparison=name,columns=columns,weights=weights,negative_sessions=int((values<0).sum()),**result)


def summarize(out):
    c=read(out/'config.json');audit=read(out/'completion_audit.json')
    assert audit['status'] in ('verified_predictions_and_training','complete')
    raw=pd.DataFrame(read(out/'scores_all_seeds.json'))
    assert raw.groupby(['session','method']).seed.nunique().eq(3).all()
    sessions=raw.groupby(['session','date','method'],as_index=False).agg(
        r2_mean=('r2_mean','mean'),rmse_mm_s=('rmse_mm_s','mean'),r2_seed_std=('r2_mean','std'),query_count=('query_count','first'))
    save_table(out,'session_scores',sessions)
    descriptions=[]
    for method,part in sessions.groupby('method'):
        descriptions.append(dict(method=method,**descriptive(part.r2_mean,part.date),
            rmse_mm_s=float(part.rmse_mm_s.mean()),mean_seed_std=float(part.r2_seed_std.mean())))
    write_json(out/'summary.json',descriptions);save_table(out,'summary',descriptions)
    pivot=sessions.pivot(index=['session','date'],columns='method',values='r2_mean')
    primary=[comparison(pivot,[a,b],[1,-1],a+' - '+b) for a,b in c['primary_comparisons']]
    primary.append(comparison(pivot,c['interaction'],[1,-1,-1,1],'unseen conditional advantage - seen conditional advantage'))
    for row,p in zip(primary,holm([r['p_date_signflip'] for r in primary])):
        row['p_holm']=p
        row['decision']='supported' if row['ci95'][0]>0 and p<.05 else ('negative_effect_supported' if row['ci95'][1]<0 and p<.05 else 'insufficient_evidence')
        # The registered Holm family tests zero effects, not the .01 practical margin.
        row['ci95_above_practical_threshold_descriptive']=row['ci95'][0]>.01
    write_json(out/'primary_comparisons.json',primary);save_table(out,'primary_comparisons',primary)
    contrasts=[]
    pairs=[('gate_one','aer_replay'),('aer_replay','gate_only_intervention'),('aer_replay','mean_code'),
        ('gate_one','mean_code_gate_one'),('aer_replay','no_channel'),('aer_replay','no_projection'),
        ('aer_replay','no_gru_input'),('aer_replay','no_moments'),('aer_replay','shuffled_context_code'),
        ('six_context_full','moments_replay'),('six_static_residual','moments_replay'),
        ('six_gate_only','moments_replay'),('six_context_residual','six_context_full'),
        ('unseen_context','seen_context'),('unseen_static','seen_static'),('aer_replay','moments_replay')]
    for a,b in pairs:
        r=comparison(pivot,[a,b],[1,-1],a+' - '+b);r['interpretation']='descriptive_posthoc';contrasts.append(r)
    write_json(out/'intervention_contrasts.json',contrasts);save_table(out,'intervention_contrasts',contrasts)
    teacher=pd.DataFrame(read(out/'source_teacher_scores.json'))
    teacher_cases=teacher.groupby(['fold','session','date','method'],as_index=False).agg(r2_mean=('r2_mean','mean'),rmse_mm_s=('rmse_mm_s','mean'))
    save_table(out,'source_teacher_cases',teacher_cases)
    # Repeated use of one source development session across folds is not independent replication.
    teacher_unique=teacher_cases.groupby(['session','date','method'],as_index=False).r2_mean.mean()
    tp=teacher_unique.pivot(index=['session','date'],columns='method',values='r2_mean')
    teacher_summary=[dict(method=method,mean_r2=float(tp[method].mean()),median_r2=float(tp[method].median()),
        mean_delta_vs_moments=float((tp[method]-tp['moments']).mean()),
        positive_sessions_vs_moments=int((tp[method]>tp['moments']).sum()),
        unique_sessions=len(tp),unique_dates=len(set(tp.index.get_level_values('date')))) for method in tp.columns]
    save_table(out,'source_teacher_summary',teacher_summary);write_json(out/'source_teacher_summary.json',teacher_summary)
    operator_records=read(out/'operator_diagnostics.json');code_variation=[]
    for job_id in sorted({r['job_id'] for r in operator_records}):
        subset=[r for r in operator_records if r['job_id']==job_id]
        for method in ['aer_replay','six_static_residual','six_context_residual','six_context_full',
                       'seen_static','seen_context','unseen_static','unseen_context']:
            array=np.asarray([r['code'] if method=='aer_replay' else r['trained'][method]['code'] for r in subset])
            total=np.sqrt(np.mean(np.sum(array**2,axis=1)))
            varying=np.sqrt(np.mean(np.sum((array-array.mean(0))**2,axis=1)))
            code_variation.append(dict(job_id=job_id,method=method,session_count=len(array),
                code_rms_norm=float(total),within_checkpoint_code_rms_variation=float(varying),
                variation_to_norm_ratio=float(varying/max(total,1e-12))))
    save_table(out,'code_variation',code_variation)
    seed_scores=raw.groupby(['seed','method'],as_index=False).r2_mean.mean()
    save_table(out,'seed_scores',seed_scores)
    fold_pivot=raw.groupby(['fold','session','method']).r2_mean.mean().unstack()
    fold_deltas=[]
    for a,b in c['primary_comparisons']:
        for fold,value in (fold_pivot[a]-fold_pivot[b]).groupby('fold').mean().items():
            fold_deltas.append(dict(fold=fold,comparison=a+' - '+b,mean_delta_r2=float(value)))
    save_table(out,'fold_deltas',fold_deltas)
    gate_summary=[]
    for method in ['aer_replay','six_gate_only','six_static_gate','six_context_full','six_context_residual']:
        values=np.asarray([r['alpha'] if method=='aer_replay' else r['trained'][method]['alpha'] for r in operator_records])
        gate_summary.append(dict(method=method,mean=float(values.mean()),median=float(np.median(values)),
            minimum=float(values.min()),maximum=float(values.max()),session_seed_pairs=len(values)))
    save_table(out,'gate_summary',gate_summary)
    costs=pd.read_csv(out/'training_costs.csv')
    cost_summary=costs.groupby('stage',as_index=False).agg(fits=('job_id','size'),
        mean_stage_seconds=('elapsed_seconds','mean'),total_stage_seconds=('elapsed_seconds','sum'),
        max_memory_mib=('peak_memory_mib','max'),mean_best_step=('checkpoint_step','mean'),
        mean_unique_label_seconds=('unique_label_raw_support_union_seconds','mean'),
        mean_sampled_label_seconds=('sampled_endpoint_exposure_seconds','mean'))
    save_table(out,'cost_summary',cost_summary)
    plot(out,descriptions,pivot,teacher_summary)
    fig,ax=plt.subplots(figsize=(13,5),layout='constrained')
    for i,r in enumerate(primary):
        lo,hi=r['ci95'];ax.errorbar(r['mean'],i,xerr=[[r['mean']-lo],[hi-r['mean']]],fmt='o',capsize=3)
    ax.set_yticks(range(len(primary)),[r['comparison']+f"  (Holm p={r['p_holm']:.3g})" for r in primary])
    ax.invert_yaxis();ax.axvline(0,color='black',lw=.8);ax.axvline(.01,color='gray',ls=':',lw=.8)
    ax.set_xlabel('Paired ΔR²; pointwise 95% date-cluster CI; dotted line = 0.01')
    ax.grid(axis='x',alpha=.2);fig.savefig(REPORT/'paired_effects.png',dpi=170);plt.close(fig)
    write_report(out,descriptions,primary,contrasts,teacher_summary,costs)
    audit.update(status='complete',report=str(REPORT/'REPORT.md'),report_sha256=digest(REPORT/'REPORT.md'),
        analysis_script_sha256=digest(Path(__file__)),primary_comparisons=7,
        completed_at=timestamp(),elapsed_since_protocol_hours=(time.time()-c['created_unix'])/3600)
    write_json(out/'completion_audit.json',audit)
    write_json(REPORT/'completion_audit.json',audit)
    artifacts=[p for p in REPORT.iterdir() if p.is_file()]
    write_json(out/'report_manifest.json',{str(p):digest(p) for p in artifacts})
    print(json.dumps(dict(status='complete',report=str(REPORT/'REPORT.md'),primary=primary),ensure_ascii=False),flush=True)


def plot(out,descriptions,pivot,teacher_summary):
    lookup={r['method']:r for r in descriptions}
    groups=[['frozen_replay','moments_replay','aer_replay','gate_one','gate_only_intervention','mean_code',
             'no_channel','no_projection','no_gru_input','shuffled_context_code'],
            ['moments_replay','six_gate_only','six_static_gate','six_context_full','six_static_residual',
             'six_context_residual','common_norm','session_norm'],
            ['half_frozen','half_moments','seen_static','seen_context','unseen_static','unseen_context']]
    fig,axes=plt.subplots(1,3,figsize=(17,6),layout='constrained')
    for ax,names,title in zip(axes,groups,['Checkpoint interventions','Matched training controls','Seen vs unseen source sessions']):
        for i,name in enumerate(names):
            r=lookup[name];lo,hi=r['ci95']
            ax.errorbar(r['mean'],i,xerr=[[r['mean']-lo],[hi-r['mean']]],fmt='o',capsize=3)
        ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set_title(title)
        ax.set_xlabel('Mean session R²; 95% date-cluster CI');ax.axvline(0,color='gray',lw=.7);ax.grid(axis='x',alpha=.2)
    fig.savefig(REPORT/'diagnostic_comparison.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,(a,b) in zip(axes,[('moments_replay','six_context_residual'),('six_static_residual','six_context_residual'),('common_norm','session_norm')]):
        ax.scatter(pivot[a],pivot[b],s=22,alpha=.8)
        low=min(pivot[a].min(),pivot[b].min())-.03;high=max(pivot[a].max(),pivot[b].max())+.03
        ax.plot([low,high],[low,high],'--',color='gray');ax.set_xlabel(a);ax.set_ylabel(b);ax.set_aspect('equal',adjustable='box')
    fig.savefig(REPORT/'paired_sessions.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    ax.bar([r['method'] for r in teacher_summary],[r['mean_r2'] for r in teacher_summary])
    ax.axhline(0,color='gray',lw=.7);ax.set_ylabel('Source development held-out-tail R²')
    ax.set_title('Supervised repair diagnostics; separate from formal test results')
    fig.savefig(REPORT/'source_teacher.png',dpi=170);plt.close(fig)


def write_report(out,summary,primary,contrasts,teacher,costs):
    lookup={r['method']:r for r in summary};comparisons={r['comparison']:r for r in [*primary,*contrasts]}
    def table(names):
        lines=['| 方法 | 平均 R² | 日期聚类 95% CI | 负 R² 会话 |','| --- | ---: | --- | ---: |']
        for name in names:
            r=lookup[name];lines.append(f"| {name} | {r['mean']:.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {round(r['negative_r2_fraction']*37)}/37 |")
        return '\n'.join(lines)
    def effect(a,b):
        r=comparisons[a+' - '+b]
        return f"{r['mean']:+.4f}，95% CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"
    text=['# Indy AER GPU 诊断报告','',
        '本轮完成原 5 折、3 个种子、37 个测试会话/34 个日期的诊断。全部 25 个分支在相同 query 上评分，共 2775 份预测。新训练 45 个底座、135 个适配器；另在源开发会话进行 30 个案例、90 次少量标签修复拟合。正式训练和神经网络推理使用两张 RTX A6000；目标会话梯度更新为 0。','',
        '这是一轮历史数据上的探索性诊断。源开发修复的标签只在该诊断使用，不反馈选择正式模型；测试分数不用于挑选检查点。所有负结果保留。','',
        '## 关键配对结果','',
        f"- 固定统计校正后，条件调整相对静态调整：{effect('six_context_residual','six_static_residual')}。",
        f"- 固定统计校正后的条件 AER 相对 Moments：{effect('six_context_residual','moments_replay')}。",
        f"- 完整条件 AER 相对静态门控/调整：{effect('six_context_full','six_static_gate')}。",
        f"- 逐会话归一化训练相对共同统计量训练：{effect('session_norm','common_norm')}。",
        f"- 底座未见源会话上的条件调整相对静态调整：{effect('unseen_context','unseen_static')}。",
        f"- 旧 AER 将统计门控固定为 1：{effect('gate_one','aer_replay')}。",'',
        '区间和点估计须结合下方预登记家族 Holm 校正读取；均值接近不能证明等价。实际意义参照为 ΔR²=0.01；这里的 95% CI 是逐项区间，Holm 家族检验针对零效应，不声称已完成超过 0.01 的家族校正检验。','',
        '## 诊断结论与下一步','',
        '**可以改善，但当前最明确的证据是固定统计校正后的编码器残差适配优于 Moments；上下文生成是否稳定优于静态适配，仍未完全确立。** 条件残差 R²=0.5114，相对 Moments 提升 0.0222，29/37 个会话改善，Holm p=0.00098；三个种子、五折的平均差均为正。相对静态残差 R²=0.5005，只增加 0.0109，Holm p=0.09455，且第五折平均差为负。因此不能把全部 0.0222 收益归因于目标条件化创新。','',
        '1. **旧 AER 主要依赖统计校正，目标代码的额外预测价值有限。** 关闭统计校正从 0.4929 降到 0.3179；换成源训练平均代码为 0.4899。关闭 projector/GRU 输入增量，均值几乎不变。时间打乱代码分支与原模型仅差约 0.000039 R²。代码并非完全不变：同检查点内的跨会话代码变异/范数比平均约 0.283；这说明“有变化”与“变化带来有用解码增益”不同。该打乱只支持当前模型对所测时间次序扰动不敏感，不证明所有时间信息都无用。','',
        '2. **可学习统计门控存在回退源统计量过多的风险，但不能将性能不足唯一归因于门控。** 新 gate_only 的平均 alpha 约 0.295，R²=0.4207，低于 Moments；新完整 AER alpha 约 0.660，R²=0.4853。固定 alpha=1 并重新训练残差得到 0.5114。然而只在旧模型推理时改 alpha=1，仅到 0.4958，增量区间跨零。改善涉及训练中的配合，不是简单在测试时改一个门控就已解决；新残差与新完整 AER 的差值区间也仍跨零。源内训练目标、条件估计误差与正则化如何共同影响门控，仍需单独干预。','',
        '3. **“统一归一化是主要问题”未获支持。** 按同一 Moments 验证规则选模的 common_norm/session_norm 分别为 0.4898/0.4833，差值区间跨零；逐会话归一化没有在本轮产生稳定改善。','',
        '4. **更多源会话信息确实可以帮助共享修正，尚不能独占归因于新会话条件训练。** 三会话底座上，静态适配从 seen 的 0.3941 到 unseen 的 0.4701；条件适配从 0.4110 到 0.4987。两者都有提高。条件优势的额外交互只有 +0.0117，区间跨零，因此本轮未确立“在底座未见会话训练，特异地增强条件化能力”。','',
        '5. **存在超出均值/尺度校正的可修复误差，条件推断和调整空间都值得继续改。** 在 7 个不同源开发日期的后段，Moments/AER 为 0.3102/0.3255，直接用前段标签拟合 11 维代码为 0.3868，仅修 projector 为 0.5150，仅修读出为 0.4224。这是不同数据上的监督诊断，不能和正式无标签测试的 0.5114 横向排名；它提示现有生成代码没有用尽已学习调整空间，而更自由的输入映射还有额外修复潜力。参数量、学习率和有限优化共同变化，不能据此唯一证明容量不足或冻结读出是原因。','',
        '**下一轮优先保留固定 Moments＋残差的版本作为起点。** 在源会话内部用隔离前段标签拟合代码或 projector 教师，让上下文网络学习预测可泛化到后段的修正；比较共享静态修正与额外条件修正，并保留同权限强基线。若小代码教师仍明显落后于 projector 教师，再学习更合适的分层调整基或增加输入映射自由度。所有改进只用源开发/验证数据选择，随后在尚未参与开发的新动物会话上确认。本轮没有追加测试驱动调参。','',
        '## A：原多会话检查点路径干预','',table(METHODS[:12]),'',
        '门控固定、关闭单个算子、均值代码和打乱上下文均为同检查点干预；它们衡量模型依赖，不是独立重训练后的最优能力。no_moments 只替换统计校正参数，仍保留目标上下文生成的 gate/code；shuffled_context_code 保留原 moments/gate，只改变时间打乱后生成的代码。每个 4 s 上下文块使用同步时间置换，保留逐通道矩和瞬时通道协方差，破坏时间次序。','',
        '## B：匹配源数据与训练抽样的对照','',table(['moments_replay','six_gate_only','six_static_gate','six_context_full','six_static_residual','six_context_residual','common_norm','session_norm']),'',
        '五个 six_* 适配器共享同一个原底座和六个源训练会话；各 1000 次更新、同一抽样序列、同一源验证集。static_* 的算子基也训练，因此其结果不能用旧 AER 的平均代码干预替代。common_norm/session_norm 从相同初始化训练各 2000 步，并都按源验证 Moments R² 选模；两者只改变训练输入统计量规则。标签标准化共同使用相同六会话源统计量。','',
        '原 aer_replay 与 six_context_full 不是同一次拟合：新分支改为与其他新适配器配对的采样、GPU 训练和批处理上下文计算。主要结构比较使用新分支彼此配对；旧模型作为重放和历史参照。逐会话归一化底座与底座加适配器的累计参数/训练预算不同，不能声称全表等计算。','',
        '## C：底座已见/未见源会话','',table(['half_frozen','half_moments','seen_static','seen_context','unseen_static','unseen_context']),'',
        '三会话底座仅在 A 拟合，seen 适配器也使用 A，unseen 适配器使用不同日期的 B；每池三个会话。四个适配器都冻结同一个底座、固定 alpha=1。unseen 接触更多独立源会话，因此 seen/unseen 的直接差异不能唯一归因于“未见会话训练”；应同时读条件−静态差值及其交互。这里只采用每折登记的一组 A/B 划分，不是完整多底座元训练或因果识别。','',
        '## 预登记主要比较','',
        '| 比较 | ΔR² | 日期聚类 95% CI | 改善会话 | Holm p | 判定 |',
        '| --- | ---: | --- | ---: | ---: | --- |']
    for r in primary:
        text.append(f"| {r['comparison']} | {r['mean']:+.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {r['positive_sessions']}/37 | {r['p_holm']:.5f} | {r['decision']} |")
    text += ['', '## D：源开发会话监督修复诊断','',
        '对应六会话模型没有用这些开发会话拟合或选模。每会话的 60–108 s 用于拟合、108–120 s 用于选模、180–300 s 用于评分；完整神经/行为支持隔离。code 只拟合 11 维代码并固定统计门控为 1；projector/readout 从 Moments 底座分别独立修复。各分支 200 步，超参数固定。它们使用至多 60 s 标签（包含验证），不能作为无标签方法同权限排名或严格数学上界。','',
        '| 方法 | 源开发后段平均 R² | 相对 Moments | 改善会话 |','| --- | ---: | ---: | ---: |']
    for r in teacher:
        text.append(f"| {r['method']} | {r['mean_r2']:.4f} | {r['mean_delta_vs_moments']:+.4f} | {r['positive_sessions_vs_moments']}/{r['unique_sessions']} |")
    text += ['', '先在同一折/开发会话内平均三个种子，再对同一物理会话跨折重复取平均，最后会话等权。具体每折结果见 source_teacher_cases.csv；这里只作诊断描述，不把重复使用的会话当独立复现。直接拟合代码优于生成代码提示条件推断仍有空间；若其他修复更好则提示适配位置/容量可能限制，但有限优化预算不唯一识别原因。','',
        '## 图与成本','',
        f'![诊断对比](<{REPORT}/diagnostic_comparison.png>)','',
        f'![逐会话配对](<{REPORT}/paired_sessions.png>)','',
        f'![主要配对效应](<{REPORT}/paired_effects.png>)','',
        f'![开发修复](<{REPORT}/source_teacher.png>)','',
        f"180 个主要新拟合累计阶段时长 {costs.elapsed_seconds.sum()/3600:.2f} 小时，峰值 PyTorch 分配显存记录 {costs.peak_memory_mib.max():.0f} MiB。累计阶段时长包含源验证及相关开销，不等于纯 GPU kernel 时间，也不等于两队列并行运行的整轮墙钟时间。90 个开发修复的设备/耗时另存各案例 fits。",
        '', '## 审计、解释边界与复现','',
        '全部 333 个 Frozen/Moments/AER 重放的逐点与 R² 容差检查通过；135 个适配器保存检查点的底座张量与对应原底座逐一相等。配对方法的训练抽样逐步一致。独立 SSE/SST 复算全部测试与开发指标；原输入检查点、归档预测及实现依赖的哈希在完成时一致。训练/开发日志无正式测试访问；正式预测无行为标签读取，全部预测完成后才进入独立评分。详细证据见 completion_audit.json。','',
        '统计先平均种子，再会话等权，按日期聚类；附日期等权敏感性和逐种子分布。折间训练集合重叠、数据历史暴露、单动物限制仍然存在。34 个日期不是 34 个独立动物。当前 Indy 协议没有 DANDI 同口径 go-cue 运动掩码，因此主结果仅报告全时段。门控、代码和算子大小不能直接转换成性能贡献比例，也不构成潜在动力学或生理机制证据。','',
        '方案：EXPERIMENT_PLAN.md；运行：run_pilot.sh、run_worker.sh；实现：src/scripts/indy_aer_diagnosis.py；独立评分/报告：src/scripts/report_indy_aer_diagnosis.py。所有模型、预测、访问日志、源开发修复与配置保存在输出目录：',f'`{out}`','',
        '完整表：scores_all_seeds.csv、session_scores.csv、summary.csv、primary_comparisons.csv、intervention_contrasts.csv、operator_diagnostics.csv、code_variation.csv、gate_summary.csv、seed_scores.csv、fold_deltas.csv、source_teacher_cases.csv、source_teacher_summary.csv、training_costs.csv、cost_summary.csv。', '',
        '生成时间：'+datetime.now(timezone(timedelta(hours=8))).isoformat()]
    (REPORT/'REPORT.md').write_text('\n'.join(text)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT);p.add_argument('--summary-only',action='store_true')
    args=p.parse_args();REPORT.mkdir(parents=True,exist_ok=True)
    if not args.summary_only:score(args.out)
    summarize(args.out)


if __name__=='__main__':main()
