"""Add the missing Indy specialist Moments baseline without changing legacy artifacts."""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import (
    AccessLedger, TimeContract, digest, identity, seal, timestamp, verify_seal, write_json,
)
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.models.reaching_context_adaptation import moments
from src.body.models.reaching_aer_benchmark import current_model
from src.body.evaluation.reaching_aer_benchmark.metrics import (
    save_predictions, validate_prediction, metrics, clustered_pair, holm,
)

PROJECT=Path(__file__).resolve().parents[2]
ORIGINAL=PROJECT/'outputs/reaching/aer_cross_animal_benchmark_20261012'
DEFAULT=PROJECT/'outputs/reaching/indy_multisession_moments_20261030'
REPORT=PROJECT/'reports/indy_multisession_moments_20261030'


def read(p):return json.loads(Path(p).read_text())


def old_prediction(job,sid,kind):
    return ORIGINAL/'predictions/core'/job['id']/f'{sid}_{kind}_60.npz'


def new_prediction(out,job,sid,kind):
    return out/'predictions'/job['id']/f'{sid}_{kind}_60.npz'


def prepare(out):
    verify_seal(ORIGINAL/'locks/CORE_FINAL_MODEL_LOCK.json','final_model')
    jobs=[j for j in read(ORIGINAL/'manifests/core_jobs.json') if j['scope'].endswith('/specialist_indy')]
    jobs.sort(key=lambda j:(j['scope'],j['seed']))
    assert len(jobs)==15 and sum(len(j['test']) for j in jobs)==111
    inventory={r['session']:r for r in read(ORIGINAL/'manifests/data_qc.json')}
    sessions=sorted({s for j in jobs for s in j['test']})
    assert len(sessions)==37 and len({inventory[s]['date'] for s in sessions})==34
    dependencies=[Path(__file__).resolve(),PROJECT/'src/body/data/reaching_aer_benchmark/contracts.py',
        PROJECT/'src/body/data/reaching_aer_benchmark/io.py',PROJECT/'src/body/data/odoherty_reaching.py',
        PROJECT/'src/body/models/reaching_aer_benchmark.py',PROJECT/'src/body/models/reaching_decoders.py',
        PROJECT/'src/body/models/reaching_context_adaptation.py',
        PROJECT/'src/body/evaluation/reaching_aer_benchmark/metrics.py',
        PROJECT/'src/body/evaluation/reaching_aer_benchmark/statistics.py',REPORT/'EXPERIMENT_PLAN.md']
    inputs={ORIGINAL/'manifests/core_jobs.json',ORIGINAL/'manifests/data_qc.json',
            ORIGINAL/'scores/core_scores.json',ORIGINAL/'tables/descriptive_statistics.json',
            ORIGINAL/'locks/CORE_FINAL_MODEL_LOCK.json'}
    model_files=[]
    for j in jobs:
        assert j['base_mode']=='multi' and not j['animal_input'] and len(j['train'])==6
        assert not(set(j['train'])&set(j['validation']) or set(j['train']+j['validation'])&set(j['test']))
        task=ORIGINAL/'runs/core'/j['id']
        cp,stats=task/'base/best.pt',task/'normalization.json'
        assert digest(cp)==read(task/'base/complete.json')['checkpoint_sha256']
        assert sorted(read(stats)['train_sessions'])==sorted(j['train'])
        inputs.update([cp,stats,task/'base/complete.json']);model_files.extend([cp,stats])
        for sid in j['test']:
            assert Path(inventory[sid]['path']).stat().st_size==inventory[sid]['bytes']
            qid=None
            for kind in ('frozen','aer'):
                p=old_prediction(j,sid,kind);meta=read(p.with_suffix('.json'))['contract']
                validate_prediction(p,meta)
                assert (meta['job_id'],meta['session'],meta['seed'],meta['method'],meta['context_seconds'])==(j['id'],sid,j['seed'],kind,60)
                if qid is not None:assert qid==meta['query_identity']
                qid=meta['query_identity'];inputs.update([p,p.with_suffix('.json')])
            inputs.add(ORIGINAL/'scores/truth'/f'{sid}_{qid[:12]}.npz')
    config=dict(created_at=timestamp(),created_unix=time.time(),analysis='posthoc_missing_baseline',
        original_root=str(ORIGINAL),context_seconds=60,gate=1,target_gradient_steps=0,
        original_jobs=15,session_seed_pairs=111,sessions=37,dates=34,seeds=[0,1,2],
        code_sha256={str(p):digest(p) for p in dependencies},
        inference_backend='native CUDA float32; cuDNN and TF32 disabled',
        replay_atol_mm_s=.001,replay_rtol=.00001,replay_r2_atol=.00001,
        primary_comparisons=['moments-frozen','aer-moments'],statistics_seed=20261013)
    write_json(out/'config.json',config,exclusive=True)
    write_json(out/'jobs.json',jobs,exclusive=True)
    write_json(out/'input_hashes.json',{str(p):digest(p) for p in sorted(inputs)},exclusive=True)
    seal(out/'protocol_lock.json','protocol',[out/'config.json',out/'jobs.json',out/'input_hashes.json'])
    seal(out/'model_lock.json','final_model',[*model_files,out/'config.json',out/'input_hashes.json'],
         target_gradient_steps=0,checkpoint_selection='existing source-validation-best')
    print(json.dumps(dict(event='prepared',jobs=len(jobs),predictions=111,out=str(out))),flush=True)


def verify(out,inputs=False):
    verify_seal(out/'protocol_lock.json','protocol')
    c=read(out/'config.json')
    for name,sha in c['code_sha256'].items():
        if digest(Path(name))!=sha:raise AssertionError('Implementation changed after lock: '+name)
    verify_seal(out/'model_lock.json','final_model')
    if inputs:
        for name,sha in read(out/'input_hashes.json').items():
            if digest(Path(name))!=sha:raise AssertionError('Legacy artifact changed: '+name)
    return c


def predict_all(out,device):
    c=verify(out)
    if not os.environ.get('TMUX') or not torch.cuda.is_available() or not device.startswith('cuda'):
        raise RuntimeError('Real tmux and CUDA required')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.enabled=False
    dev=torch.device(device);torch.cuda.set_device(dev);torch.cuda.reset_peak_memory_stats(dev)
    start=time.time();jobs=read(out/'jobs.json')
    inventory={r['session']:r for r in read(ORIGINAL/'manifests/data_qc.json')}
    models={};stats={};before={}
    for j in jobs:
        task=ORIGINAL/'runs/core'/j['id']
        model=current_model().to(dev).eval().requires_grad_(False)
        state=torch.load(task/'base/best.pt',map_location='cpu',weights_only=False)['model']
        model.load_state_dict(state);models[j['id']]=model;before[j['id']]=state
        stats[j['id']]=[torch.tensor(read(task/'normalization.json')[k],device=dev)
                        for k in ('neural_mean','neural_std','velocity_mean','velocity_std')]
    replay=[];files=[]
    for sid in sorted({s for j in jobs for s in j['test']}):
        selected=[j for j in jobs if sid in j['test']];assert sorted(j['seed'] for j in selected)==[0,1,2]
        ledger=AccessLedger(out/'neural_access.jsonl',{sid:'test'},'indy_multisession_moments',out/'model_lock.json')
        reader=NeuralReader(Path(inventory[sid]['path']),TimeContract(),ledger)
        query=reader.contract.query_endpoints(reader.start,reader.stop,60,20)
        support=reader.contract.neural_support(query);qid=identity(query.tolist())
        context=reader.context(60)
        # CPU moment reduction deliberately matches the original Moments implementation.
        tm,ts=moments(context)
        parameter_path=out/'target_parameters'/f'{sid}.npz';parameter_path.parent.mkdir(parents=True,exist_ok=True)
        if parameter_path.exists():
            with np.load(parameter_path) as p:
                np.testing.assert_array_equal(p['mean'],tm.numpy());np.testing.assert_array_equal(p['std'],ts.numpy())
        else:
            np.savez_compressed(parameter_path,mean=tm.numpy(),std=ts.numpy(),intervals_s=context.intervals_s)
        tm,ts=tm.to(dev),ts.to(dev)
        first=int(np.floor((query[0]-reader.start)/.004))-99
        last=int(np.rint((query[-1]-reader.start)/.004))
        ends=reader.start+np.arange(first,last+1)*.004
        neural=torch.from_numpy(reader.counts(ends,allowed=(reader.start+60,reader.stop),purpose='frozen_query_inference')).to(dev)
        indices=torch.as_tensor(np.rint((query-reader.start)/.004).astype(int)-first,device=dev)
        offsets=torch.arange(-99,1,device=dev)
        for j in selected:
            old_meta=read(old_prediction(j,sid,'frozen').with_suffix('.json'))['contract']
            assert qid==old_meta['query_identity']
            model=models[j['id']];nm,ns,ym,ys=stats[j['id']]
            contract=dict(job_id=j['id'],scope=j['scope'],session=sid,date=inventory[sid]['date'],
                animal='indy',seed=j['seed'],context_seconds=60,time_contract=asdict(reader.contract),
                query_identity=qid,units='mm/s',model_lock_sha256=digest(out/'model_lock.json'),
                base_checkpoint_sha256=digest(ORIGINAL/'runs/core'/j['id']/'base/best.pt'),
                target_parameters_sha256=digest(parameter_path),target_gradient_steps=0,
                source_data_sha256=inventory[sid]['sha256'])
            for kind,mean,std in [('moments',tm,ts),('frozen_replay',nm,ns)]:
                p=new_prediction(out,j,sid,kind);meta=dict(contract,method=kind)
                if p.exists():validate_prediction(p,meta)
                else:
                    output=[]
                    with torch.inference_mode():
                        for begin in range(0,len(query),384):
                            x=neural[indices[begin:begin+384,None]+offsets[None]]
                            y=model.velocity_decoder(model.encoder((x-mean)/std)[:,-1])*ys+ym
                            output.append(y.cpu().numpy())
                    save_predictions(p,np.concatenate(output),query,support,contract=meta)
                files.append(str(p))
            with np.load(new_prediction(out,j,sid,'frozen_replay')) as new,np.load(old_prediction(j,sid,'frozen')) as old:
                np.testing.assert_array_equal(new['endpoints_s'],old['endpoints_s'])
                np.testing.assert_allclose(new['prediction'],old['prediction'],atol=c['replay_atol_mm_s'],rtol=c['replay_rtol'])
                replay.append(dict(job_id=j['id'],session=sid,seed=j['seed'],
                                   max_abs_prediction_error_mm_s=float(np.max(np.abs(new['prediction']-old['prediction'])))))
        del neural,context
        print(json.dumps(dict(event='session_predicted',session=sid,session_seed_pairs=len(replay),elapsed_seconds=time.time()-start)),flush=True)
    assert len(replay)==111 and len(files)==222
    for jid,model in models.items():
        assert all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in before[jid].items())
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    write_json(out/'prediction_complete.json',dict(status='complete',files=files,replay_checks=replay,
        frozen_state_unchanged=True,device=str(dev),physical_cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu_name=torch.cuda.get_device_name(dev),peak_memory_mib=torch.cuda.max_memory_allocated(dev)/2**20,
        elapsed_seconds=time.time()-start,at_utc=timestamp()))


def independent(y,p):
    y,p=y.astype(np.float64),p.astype(np.float64)
    ss=((y-p)**2).sum(0);vv=((y-y.mean(0))**2).sum(0)
    return float((1-ss/vv).mean())


def csv_write(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        for r in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def score(out):
    from src.body.evaluation.reaching_aer_benchmark.statistics import descriptive
    c=verify(out,inputs=True);completed=read(out/'prediction_complete.json')
    assert completed['status']=='complete' and len(completed['files'])==222
    assert sorted(completed['files'])==sorted(str(p) for p in (out/'predictions').glob('*/*.npz'))
    jobs=read(out/'jobs.json');inventory={r['session']:r for r in read(ORIGINAL/'manifests/data_qc.json')}
    old_scores={(r['job_id'],r['session'],r['method']):r for r in read(ORIGINAL/'scores/core_scores.json')
                if r['context_seconds']==60 and r['scope'].endswith('/specialist_indy')}
    rows=[];replay_errors=[];truth_cache={};metric_error=0.
    for j in jobs:
        for sid in j['test']:
            qid=read(new_prediction(out,j,sid,'moments').with_suffix('.json'))['contract']['query_identity']
            truth_path=ORIGINAL/'scores/truth'/f'{sid}_{qid[:12]}.npz'
            if sid not in truth_cache:
                # Labels are accessed only in this separate phase after every prediction exists.
                with np.load(truth_path) as f:
                    support=f['behavior_support_s'];row=inventory[sid]
                    ledger=AccessLedger(out/'scoring_access.jsonl',{sid:'test'},'independent_supplement_score',out/'model_lock.json')
                    ledger.record(sid,'behavior',(float(support[:,0].min()),float(support[:,1].max())),
                                  allowed=(row['metadata']['recording_start_s'],row['metadata']['recording_end_s']),purpose='score')
                    truth_cache[sid]=(f['truth'],f['endpoints_s'])
            y,times=truth_cache[sid]
            for kind in ('frozen','moments','aer','frozen_replay'):
                p=new_prediction(out,j,sid,kind) if kind in ('moments','frozen_replay') else old_prediction(j,sid,kind)
                meta=read(p.with_suffix('.json'))['contract'];validate_prediction(p,meta)
                assert meta['query_identity']==qid
                with np.load(p) as a:
                    np.testing.assert_array_equal(a['endpoints_s'],times)
                    estimate=a['prediction'];result=metrics(y,estimate)
                    error=abs(result['r2_mean']-independent(y,estimate));metric_error=max(metric_error,error)
                    assert error<1e-12
                if kind in ('frozen','aer'):
                    old=old_scores[j['id'],sid,kind]
                    for name in ('r2_mean','r2_xy','r2_variance_weighted','rmse_mm_s'):
                        np.testing.assert_allclose(result[name],old[name],rtol=1e-10,atol=1e-10)
                if kind=='frozen_replay':
                    error=abs(result['r2_mean']-old_scores[j['id'],sid,'frozen']['r2_mean'])
                    assert error<=c['replay_r2_atol'];replay_errors.append(error);continue
                rows.append(dict(job_id=j['id'],fold=int(j['scope'].split('/')[1]),seed=j['seed'],session=sid,
                                 date=inventory[sid]['date'],method=kind,**result,prediction_path=str(p)))
    assert len(rows)==333 and len(replay_errors)==111
    sessions=[]
    for sid in sorted(truth_cache):
        for method in ('frozen','moments','aer'):
            items=[r for r in rows if r['session']==sid and r['method']==method]
            assert sorted(r['seed'] for r in items)==[0,1,2]
            sessions.append(dict(session=sid,date=inventory[sid]['date'],fold=items[0]['fold'],method=method,
                r2_mean=float(np.mean([r['r2_mean'] for r in items])),r2_x=float(np.mean([r['r2_xy'][0] for r in items])),
                r2_y=float(np.mean([r['r2_xy'][1] for r in items])),rmse_mm_s=float(np.mean([r['rmse_mm_s'] for r in items])),
                seed_sd=float(np.std([r['r2_mean'] for r in items],ddof=1)),query_count=items[0]['query_count']))
    summaries=[];pairs=[]
    for method in ('frozen','moments','aer'):
        items=[r for r in sessions if r['method']==method]
        summaries.append(dict(method=method,**descriptive([r['r2_mean'] for r in items],[r['date'] for r in items]),
                              rmse_mm_s=float(np.mean([r['rmse_mm_s'] for r in items]))))
    for first,second in [('moments','frozen'),('aer','moments')]:
        a={r['session']:r for r in sessions if r['method']==first};b={r['session']:r for r in sessions if r['method']==second}
        names=sorted(a);delta=np.array([a[s]['r2_mean']-b[s]['r2_mean'] for s in names]);dates=np.array([a[s]['date'] for s in names])
        pairs.append(dict(comparison=f'{first} - {second}',**clustered_pair(delta,dates,family_size=2)))
    for r,p in zip(pairs,holm([p['p_date_signflip'] for p in pairs])):
        r['holm_p']=p;r['status']='supported' if p<.05 and r['mean']>0 else ('not supported' if p<.05 and r['mean']<0 else 'insufficient evidence')
    for name,data in [('scores_all_seeds',rows),('session_scores',sessions),('summary',summaries),('paired_comparisons',pairs)]:
        write_json(out/f'{name}.json',data);csv_write(REPORT/f'{name}.csv',data)
    verify(out,inputs=True)
    table='\n'.join(f"| {r['method']} | {r['mean']:.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {r['median']:.4f} | {round(r['negative_r2_fraction']*37)}/37 | {r['rmse_mm_s']:.2f} |" for r in summaries)
    comparisons='\n'.join(f"| {r['comparison']} | {r['mean']:+.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {r['positive_sessions']}/37 | {r['holm_p']:.5f} | {r['status']} |" for r in pairs)
    text=f'''# Indy 多会话底座 Moments 补测报告

已补齐 5 折、3 个种子的全部 111 份直接统计校正预测，覆盖原有 37 个 Indy 测试会话、34 个日期。复用 15 个多会话底座最优检查点，每折使用原定 6 个源训练会话，没有重新训练、重新选择检查点或拟合目标标签。

| 方法 | 平均 R² | 日期聚类 95% CI | 会话中位数 | 负 R² 会话 | 平均 RMSE/mm·s⁻¹ |
| --- | --- | --- | --- | --- | --- |
{table}

Moments 直接使用各目标会话前 60 s 无标签神经上下文的均值/标准差，门控固定为 1，后面的编码器、projector 和读出完全冻结。Frozen 使用原源训练统计量。AER 复用此前完整适配结果。

以上是原协议的连续全时段二维速度 R²，不是 DANDI 的 go-cue 运动时段 R²。每个会话先计算 x/y R² 的算术均值，再对三个种子平均，最后对 37 个会话等权平均；没有先平均三个模型的预测，也不把重叠窗口当独立样本。日期等权结果也保存在 summary.csv。

| 配对比较 | ΔR² | 日期聚类 95% CI | 改善会话 | Holm p（2 项） | 判定 |
| --- | --- | --- | --- | --- | --- |
{comparisons}

区间与符号置换按 34 个日期聚类；这是既有数据上的补充分析，训练折重叠、历史数据暴露和单动物限制仍然存在。上述判定只针对当前会话对照，不构成跨动物推广或生理机制证据。

新增预测在 GPU 上完成，Frozen 复算逐点匹配原 CPU 预测：111 个对照全部通过，最大速度差 {max(r['max_abs_prediction_error_mm_s'] for r in completed['replay_checks']):.8f} mm/s，最大 R² 差 {max(replay_errors):.3g}。完整新预测保存后才由独立评分阶段读取原评分真值。三个方法使用相同 query 时点、原 28 ms 计数/4 ms 步长/100 步历史/50 ms 行为延迟和源速度反归一化；每 20 ms 评分。全部 333 个方法×会话×种子指标经独立 SSE/SST 公式核验，最大误差 {metric_error:.3g}；Frozen/AER 重算分数也匹配原评分表。

15 个底座的全部张量保持不变，目标梯度步数为 0；原检查点、归一化、Frozen/AER 预测和真值的输入哈希在补测后全部一致。设备 {completed['gpu_name']}，物理 GPU {completed['physical_cuda_visible_devices']}，推断阶段 {completed['elapsed_seconds']/60:.2f} 分钟，峰值 PyTorch 分配显存 {completed['peak_memory_mib']:.0f} MiB。

首次 cuDNN float32 推断在一个值处超过原定数值容差，未进入评分。经相同输入批次检查，CPU 完全复现归档预测，原生 CUDA float32 也满足原容差，因此在评分前改为原生 CUDA 后端并重跑全部预测；没有放宽容差或按 R² 挑选后端。首轮失败日志、代码/方案快照及 `backend_diagnostic.json` 保留在输出父目录，详见方案修订。

逐会话与逐种子表在本目录的 `session_scores.csv`、`scores_all_seeds.csv`；配对分析在 `paired_comparisons.csv`。协议为 `EXPERIMENT_PLAN.md`。新预测、参数、访问记录、输入指纹和完成审计位于 `{out}`。原实验目录未修改。
'''
    (REPORT/'REPORT.md').write_text(text)
    write_json(out/'completion_audit.json',dict(status='complete',at_utc=timestamp(),new_moments_predictions=111,
        frozen_replay_predictions=111,comparison_score_rows=333,sessions=37,dates=34,seeds=[0,1,2],
        original_inputs_unchanged=True,model_weights_unchanged=True,target_gradient_steps=0,
        max_replay_r2_error=max(replay_errors),independent_metric_max_error=metric_error,
        report_sha256=digest(REPORT/'REPORT.md'),elapsed_seconds=time.time()-c['created_unix']))
    print(json.dumps(dict(event='completed',summary=summaries,comparisons=pairs,report=str(REPORT/'REPORT.md'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('command',choices=['prepare','predict','score']);p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    if args.command=='prepare':prepare(args.out)
    elif args.command=='predict':predict_all(args.out,args.device)
    else:score(args.out)
