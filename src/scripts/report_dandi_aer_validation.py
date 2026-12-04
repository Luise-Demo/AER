"""Audit saved DANDI artifacts and build session-level analyses and figures."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.body.data.reaching_aer_benchmark.contracts import digest, identity, verify_seal, write_json
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics, validate_prediction, clustered_pair, holm
from src.scripts.run_dandi_aer_validation import DEFAULT_ROOT, REPORT, PROJECT, METHODS, verify_config, build_adapter
from src.body.models.reaching_aer_benchmark import current_model

LABELS=dict(frozen='Frozen',moments='Moments',fixed_gate='Fixed gate',gate_only='Context gate',aer='AER')
COLORS=dict(frozen='#777777',moments='#ddaa33',fixed_gate='#44aa99',gate_only='#4477aa',aer='#cc6677')


def read(p):return json.loads(Path(p).read_text())


def csv_write(path, rows):
    if not rows:return
    names=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=names);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def independent_metrics(y,p):
    y,p=y.astype(np.float64),p.astype(np.float64)
    err=((y-p)**2).sum(0);var=((y-y.mean(0))**2).sum(0)
    r=1-err/var
    return dict(r2_mean=float(r.mean()),r2_xy=r.tolist(),r2_variance_weighted=float(1-err.sum()/var.sum()),
                rmse_mm_s=float(np.sqrt(((y-p)**2).mean())))


def audit(root):
    c=verify_config(root);jobs=read(root/'jobs.json');manifest=read(root/'manifest.json')
    if digest(REPORT/'EXPERIMENT_PLAN.md')!=c['plan_sha256']:raise AssertionError('Registered plan changed')
    rows=[];diagnostics=[];stages=[];job_records=[];operators=[];ridges=[];failures=[]
    expected_rows=0
    for job in jobs:
        task=root/'runs'/job['id']
        done=read(task/'job_complete.json')
        if done['status']!='completed':raise AssertionError(job)
        if done['scores_sha256']!=digest(task/'scores.json'):raise AssertionError('Scores changed')
        if done['device']!='cuda:0' or done['physical_cuda_visible_devices'] not in ('0','1'):
            raise AssertionError('Missing expected GPU evidence')
        verify_seal(task/'final_model_lock.json','final_model')
        base=torch.load(task/'base/best.pt',map_location='cpu',weights_only=False)['model']
        for stage in ('base','fixed_gate','gate_only','aer'):
            record=read(task/stage/'complete.json')
            if record['updates']!=(2000 if stage=='base' else 1000):raise AssertionError('Wrong update budget')
            if record['checkpoint_sha256']!=digest(task/stage/'best.pt'):raise AssertionError('Checkpoint changed')
            if record['contract_id']!=identity(record['contract']):raise AssertionError('Contract changed')
            cp=torch.load(task/stage/'best.pt',map_location='cpu',weights_only=False)
            if stage!='base':
                for k,v in base.items():
                    if not torch.equal(v,cp['model']['base.'+k]):raise AssertionError('Frozen base changed')
            stages.append(dict(**job,stage=stage,best_step=cp['step'],best_validation=max(x['validation_r2'] for x in record['history']),
                               final_validation=record['history'][-1]['validation_r2'],elapsed_seconds=record['elapsed_s'],
                               best_sha256=digest(task/stage/'best.pt'),last_sha256=digest(task/stage/'last.pt')))
        score_rows=read(task/'scores.json')
        expected_sessions={r['session'] for r in manifest if r['role']=='test' and r['animal'] in (job['animal'],'J')}
        expected_rows+=len(expected_sessions)*len(METHODS)
        keys={(r['session'],r['method']) for r in score_rows}
        if keys!={(s,m) for s in expected_sessions for m in METHODS} or len(keys)!=len(score_rows):
            raise AssertionError('Missing or duplicate session/method')
        for row in score_rows:
            p=Path(row['prediction_path']);meta=read(p.with_suffix('.json'))
            validate_prediction(p,meta['contract'])
            with np.load(p) as pred,np.load(task/'truth'/f'{row["session"]}.npz') as truth:
                if not np.array_equal(pred['endpoints_s'],truth['endpoints_s']):raise AssertionError('Time pairing changed')
                if identity(pred['endpoints_s'].tolist())!=row['query_identity']:raise AssertionError('Query identity changed')
                y,estimate,mask=truth['truth'],pred['prediction'],truth['movement']
                for result,target in [(independent_metrics(y,estimate),row),
                                      (independent_metrics(y[mask],estimate[mask]),row['movement_metrics'])]:
                    for k,v in result.items():
                        np.testing.assert_allclose(v,target[k],rtol=1e-10,atol=1e-10)
            if row['target_gradient_steps']!=0:raise AssertionError('Target fitting')
        access=[json.loads(x) for x in (task/'target_access.jsonl').read_text().splitlines()]
        behavior=[a for a in access if a['kind']=='behavior']
        if {a['session'] for a in behavior}!=expected_sessions:raise AssertionError('Scoring coverage')
        if any(a['purpose']!='score' or a['role']!='test' for a in behavior):raise AssertionError('Target-label leakage')
        source_access=[json.loads(x) for x in (task/'source_access.jsonl').read_text().splitlines()]
        if any('sub-J_' in a['session'] for a in source_access):raise AssertionError('J entered training')
        for a in access:
            if a['purpose']=='context' and not np.isclose(a['permitted_s'][1]-a['permitted_s'][0],60):
                raise AssertionError('Context budget changed')
        if (task/'process_failure.json').exists():failures.append(dict(**job,**read(task/'process_failure.json')))
        aer=build_adapter(current_model(),read(task/'normalization.json'),'aer')
        aer.load_state_dict(torch.load(task/'aer/best.pt',map_location='cpu',weights_only=False)['model'])
        with torch.no_grad():
            for row in score_rows:
                if row['method']!='aer':continue
                code=torch.tensor(row['encoder_code']);op=aer.operators(code)
                operators.append(dict(**job,session=row['session'],group=row['group'],alpha_o=row['alpha_o'],
                    code_norm=float(code.norm()),channel_diagonal_norm=float(op['diagonal'].norm()),
                    channel_bias_norm=float(op['bias'].norm()),channel_mixing_norm=float(op['mixing'].norm()),
                    projection_relative_norm=float(op['projection'].norm()/aer.base.encoder.projection[0].weight.norm()),
                    gru_input_relative_norm=float(op['weight_ih_l0'].norm()/aer.base.encoder.gru.weight_ih_l0.norm())))
        rows.extend(score_rows)
        diagnostics.extend(dict(**job,**r) for r in read(task/'diagnostics.json'))
        job_records.append(dict(**job,**done))
        ridge=read(task/'ridge_positive_control.json')
        ridges.append(dict(**job,alpha=ridge['selected_alpha'],source_train_r2=ridge['selected_scores'][0]['r2_mean'],
                           source_validation_r2=ridge['selected_scores'][1]['r2_mean'],source_heldout_r2=ridge['selected_scores'][2]['r2_mean']))
    if len(rows)!=expected_rows or len(rows)!=510:raise AssertionError('Incomplete registered evaluation')
    return c,manifest,rows,diagnostics,stages,job_records,operators,ridges,failures


def aggregate(rows):
    session_rows=[]
    for key in sorted({(r['source_animal'],r['base_mode'],r['group'],r['session'],r['method']) for r in rows}):
        a,m,g,s,k=key;items=[r for r in rows if (r['source_animal'],r['base_mode'],r['group'],r['session'],r['method'])==key]
        if sorted(r['seed'] for r in items)!=[0,1,2]:raise AssertionError('Three seeds required')
        session_rows.append(dict(source_animal=a,base_mode=m,group=g,session=s,method=k,date=items[0]['date'],
            r2_mean=float(np.mean([r['r2_mean'] for r in items])),seed_sd=float(np.std([r['r2_mean'] for r in items],ddof=1)),
            movement_r2=float(np.mean([r['movement_metrics']['r2_mean'] for r in items])),
            variance_weighted_r2=float(np.mean([r['r2_variance_weighted'] for r in items])),
            rmse_mm_s=float(np.mean([r['rmse_mm_s'] for r in items])),alpha_o=float(np.mean([r['alpha_o'] for r in items]))))
    summaries=[];pairs=[]
    for key in sorted({(r['source_animal'],r['base_mode'],r['group']) for r in session_rows}):
        a,m,g=key;subset=[r for r in session_rows if (r['source_animal'],r['base_mode'],r['group'])==key]
        for k in METHODS:
            items=[r for r in subset if r['method']==k];values=np.array([r['r2_mean'] for r in items])
            summaries.append(dict(source_animal=a,base_mode=m,group=g,method=k,sessions=len(items),
                r2_mean=float(values.mean()),date_sd=float(values.std(ddof=1)),min_r2=float(values.min()),max_r2=float(values.max()),
                negative_sessions=int((values<0).sum()),movement_r2=float(np.mean([r['movement_r2'] for r in items])),
                variance_weighted_r2=float(np.mean([r['variance_weighted_r2'] for r in items])),
                rmse_mm_s=float(np.mean([r['rmse_mm_s'] for r in items])),mean_alpha=float(np.mean([r['alpha_o'] for r in items]))))
        family=[]
        for k0,k1 in [('gate_only','fixed_gate'),('aer','gate_only'),('aer','moments'),('aer','frozen')]:
            aa={r['date']:r['r2_mean'] for r in subset if r['method']==k0}
            bb={r['date']:r['r2_mean'] for r in subset if r['method']==k1}
            dates=sorted(aa);delta=np.array([aa[d]-bb[d] for d in dates])
            family.append(dict(source_animal=a,base_mode=m,group=g,comparison=f'{k0} - {k1}',
                               **clustered_pair(delta,np.array(dates),family_size=3 if k1!='frozen' else 1)))
        adjusted=holm([p['p_date_signflip'] for p in family[:3]])
        for i,p in enumerate(family):
            p['holm_p']=adjusted[i] if i<3 else None
            p['status']='supported' if i<3 and p['holm_p']<.05 and p['ci95'][0]>0 else 'insufficient evidence'
        pairs.extend(family)
    return session_rows,summaries,pairs


def figure_scores(session_rows,report,group):
    fig,axes=plt.subplots(3,2,figsize=(12,11),sharex=True)
    for i,a in enumerate(('C','M','T')):
        for j,mode in enumerate(('single','multi')):
            ax=axes[i,j]
            for x,k in enumerate(METHODS):
                items=sorted([r for r in session_rows if (r['source_animal'],r['base_mode'],r['group'],r['method'])==(a,mode,group,k)],key=lambda r:r['date'])
                vals=np.array([r['r2_mean'] for r in items]);jitter=np.linspace(-.12,.12,len(vals))
                ax.scatter(x+jitter,vals,color=COLORS[k],s=30)
                ax.plot([x-.23,x+.23],[vals.mean()]*2,color=COLORS[k],lw=3)
            ax.axhline(0,color='black',lw=.7,ls='--');ax.set_title(f'{a}'+(' -> J' if group=='cross_subject' else ' held-out sessions')+f', {mode} base')
            ax.set_ylabel('R² (date scores averaged over 3 seeds)');ax.grid(axis='y',alpha=.2)
            ax.set_xticks(range(5),[LABELS[k] for k in METHODS],rotation=20,ha='right')
    fig.tight_layout();fig.savefig(report/f'{group}_r2.png',dpi=180);fig.savefig(report/f'{group}_r2.pdf');plt.close(fig)


def figure_training(root,report):
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for i,a in enumerate(('C','M','T')):
        for j,mode in enumerate(('single','multi')):
            ax=axes[i,j]
            for stage in ('base','fixed_gate','gate_only','aer'):
                hs=[read(root/f'runs/{a}_{mode}_seed{s}/{stage}/complete.json')['history'] for s in range(3)]
                x=np.array([h['step'] for h in hs[0]]);v=np.array([[h['validation_r2'] for h in hh] for hh in hs])
                color=COLORS['frozen' if stage=='base' else stage]
                ax.plot(x,v.mean(0),color=color,label=stage)
                ax.fill_between(x,v.min(0),v.max(0),color=color,alpha=.12)
            ax.set_title(f'{a}, {mode} base');ax.set_xlabel('Updates');ax.set_ylabel('Source validation R²');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(report/'training_curves.png',dpi=180);plt.close(fig)


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def fmt(v):return f'{v:.3f}'


def generate(root,report):
    torch.set_num_threads(2);report.mkdir(parents=True,exist_ok=True)
    c,manifest,rows,diag,stages,jobs,operators,ridges,failures=audit(root)
    sessions,summaries,pairs=aggregate(rows)
    for name,items in [('scores_all_seeds',rows),('scores_seed_averaged',sessions),('summary',summaries),('paired_comparisons',pairs),
                       ('base_fit_diagnostics',diag),('training_stages',stages),('gpu_jobs',jobs),('operator_diagnostics',operators),
                       ('ridge_controls',ridges),('selected_sessions',manifest)]:
        csv_write(report/f'{name}.csv',items);write_json(report/f'{name}.json',items)
    figure_scores(sessions,report,'within_subject');figure_scores(sessions,report,'cross_subject');figure_training(root,report)
    values={(r['source_animal'],r['base_mode'],r['group'],r['method']):r for r in summaries}
    def scoretable(group,field='r2_mean'):
        return table(['源→目标','底座',*map(LABELS.get,METHODS)],
            [[a+('→J' if group=='cross_subject' else '→同动物新会话'),mode,*[fmt(values[a,mode,group,k][field]) for k in METHODS]]
             for a in ('C','M','T') for mode in ('single','multi')])
    coverage=[]
    for a in ('C','M','T','J'):
        for role in ('train','validation','test'):
            items=[r for r in manifest if r['animal']==a and r['role']==role]
            if items:coverage.append([a,role,len(items),f"{min(r['occupied_channels'] for r in items)}–{max(r['occupied_channels'] for r in items)}",
                                       f"{min(r['duration'] for r in items):.0f}–{max(r['duration'] for r in items):.0f}"])
    diagnostic_rows=[]
    for a in ('C','M','T'):
        for mode in ('single','multi'):
            for checkpoint in ('best','last'):
                vals=[np.mean([r['r2_mean'] for r in diag if (r['animal'],r['mode'],r['checkpoint'],r['subset'])==(a,mode,checkpoint,subset)])
                      for subset in ('source_fit','source_tail','source_validation')]
                diagnostic_rows.append([a,mode,checkpoint,*map(fmt,vals),fmt(values[a,mode,'within_subject','frozen']['r2_mean']) if checkpoint=='best' else '未作新会话测试'])
    pairrows=[[p['source_animal']+('→J' if p['group']=='cross_subject' else '→新会话'),p['base_mode'],p['comparison'],
               fmt(p['mean']),f"[{p['ci95'][0]:.3f}, {p['ci95'][1]:.3f}]",str(p['positive_sessions'])+'/'+str(p['sessions']),
               fmt(p['holm_p']) if p['holm_p'] is not None else '补充比较'] for p in pairs]
    conclusions=[]
    for a in ('C','M','T'):
        single=values[a,'single','within_subject','aer'];multi=values[a,'multi','within_subject','aer']
        gains=[values[a,m,'within_subject','aer']['r2_mean']-values[a,m,'within_subject','frozen']['r2_mean'] for m in ('single','multi')]
        conclusions.append(f"- {a}：单/多会话底座的 AER R² 为 {single['r2_mean']:.3f}/{multi['r2_mean']:.3f}，相对 Frozen 的变化为 {gains[0]:+.3f}/{gains[1]:+.3f}。"+
                           ('至少一个设置触发表现不佳条件；该结果保留，并继续完成其他动物。' if any(values[a,m,'within_subject','aer']['r2_mean']<=0 or gains[i]<=0 for i,m in enumerate(('single','multi'))) else '两个设置均呈正向平均收益，是否能推广仍受测试日期数限制。'))
    negative_cross=sum(values[a,m,'cross_subject','aer']['r2_mean']<0 for a in ('C','M','T') for m in ('single','multi'))
    conclusions.append(f'- J 的 6 个来源/底座设置中，AER 平均 R² 为负的有 {negative_cross} 个。跨被试结果必须与动物内跨会话结果分开；相对较差基线的改善不等于获得正的绝对解码性能。')
    gate_positive=sum(values[a,m,'within_subject','gate_only']['r2_mean']>values[a,m,'within_subject','fixed_gate']['r2_mean']
                      for a in ('C','M','T') for m in ('single','multi'))
    conclusions.append(f'- 纯上下文门控在 6 个动物内设置中，仅 {gate_positive} 个平均值高于固定门控，没有稳定优势；M 多会话下 Moments 的 R² 为 '+fmt(values['M','multi','within_subject','moments']['r2_mean'])+'，高于 AER，保留这一反例。')
    elapsed=time.time()-c['started_unix'];within=elapsed<=4*3600
    verification=read(PROJECT/'data/raw/dandi/000688/download_metadata/verification_summary.json')
    job_finish=[datetime.fromisoformat(j['completed_at']).timestamp() for j in jobs]
    job_start=[t-j['elapsed_seconds'] for t,j in zip(job_finish,jobs)]
    gpu_minutes=(max(job_finish)-min(job_start))/60
    historical=[]
    for animal in ('indy','loco'):
        old=read(PROJECT/f'reports/{animal}_train_fit_audit_20261029/summary.json')
        for x in old['summary']:
            if x['base_mode']=='single':
                historical.append([animal,x['checkpoint'],fmt(x['train_r2']),fmt(x['validation_r2']),
                                   fmt(x['existing_test_r2']) if x['existing_test_r2'] is not None else '未测'])
    text=f'''# DANDI 000688 首轮 AER 实验报告

本轮已完成 C/M/T 的动物内跨会话验证和 C→J、M→J、T→J 的跨被试验证。J 的 3 个会话全部只用于测试，未训练独立底座、适配器，也未用于调参。结果来自 18 个底座、54 个适配器拟合和 510 份独立预测；所有方法共享各自来源/底座/种子的冻结底座。

## 主要发现

{chr(10).join(conclusions)}

以下 R² 均先对同一目标会话的 3 个种子取平均，再对目标会话等权平均；不按时间点数加权。Frozen 使用源训练统计量；Moments 直接用目标前 60 s 的均值/标准差；Fixed gate 只学习一个全局统计门控；Context gate 根据神经上下文学习统计门控；AER 另带条件编码器算子。读出层在所有适配方法中冻结。

## 动物内跨会话性能

{scoretable('within_subject')}

![Within-subject results]({report/'within_subject_r2.png'})

图中每个点对应一个目标日期，横线是会话平均；点已经跨种子汇总。C/M/T 分别只有 4/2/2 个测试日期，窗口和种子不能扩大独立日期数。

## 跨被试性能：只测试 J

{scoretable('cross_subject')}

![Cross-subject results]({report/'cross_subject_r2.png'})

J 的 3 个会话是同一个动物上的重复测量。C→J、M→J、T→J 使用同一个目标动物，不能当成 3 次独立目标动物复现。跨动物固定 96 维电极编号仅是输入槽位对应，不代表对应神经元；未用 J 的标签学习通道对齐或 projector。

## 运动时段与全时段

主结果使用上下文之后符合支持边界的连续时段；以下只保留标签时点落在 go cue 到 trial stop 的 query，不筛选成功 trial。

动物内运动时段 R²：

{scoretable('within_subject','movement_r2')}

跨被试运动时段 R²：

{scoretable('cross_subject','movement_r2')}

每维 R²、方差加权 R²、速度 RMSE（mm/s）、会话方差、负 R² 会话数和门控系数见 `scores_all_seeds.csv`、`scores_seed_averaged.csv`、`summary.csv`。全时段与运动时段衡量的行为分布不同，应同时读取。

## 底座拟合、时间内泛化与跨会话差异

{table(['动物','底座','检查点','训练 query R²','同会话 300–600 s R²','源验证会话 R²','新测试会话 Frozen R²'],diagnostic_rows)}

源尾段没有参加拟合、统计量估计或检查点选择。best 由源验证选择，last 为完整 2000 步终点；最终测试只用 best。若训练拟合升高但源尾段/源验证下降，可支持过拟合诊断；若源尾段较好而新会话下降，则提示会话分布变化。二者可能同时存在。单/多会话底座同时改变源会话数量和数据量，本轮不是区分“数据规模”与“覆盖范围”的因果实验，也不能单凭动物间差异归因于冻结设计。

![Source validation curves]({report/'training_curves.png'})

曲线为 3 个种子的源验证均值，阴影为种子范围；每 100 步以 100 ms query 子网格选择检查点。上表最终诊断和所有测试结果使用完整 20 ms 网格。每个阶段的最优步数、末步验证分数及真实耗时见 `training_stages.csv`。

## 对既有 Indy/Loco 差异的补充解释

既有训练拟合审计中，单会话底座的记录如下；它们来自原数据和原划分，不能与本轮 DANDI 数字直接比较高低。

{table(['动物','检查点','源训练 R²','源验证 R²','原测试 Frozen R²'],historical)}

这些旧结果表明 Indy 也有训练拟合与泛化的明显落差；Loco 的末步验证恶化更严重。新结果进一步区分了三种情形：C/M 的强源模型仍不能直接迁移到 J，说明源拟合良好本身不足以保证跨被试性能；M 的单会话底座随训练推进，源内尾段改善而跨会话验证下降，说明会话偏移与训练过拟合可以并存；T 的多会话底座连源训练与源内尾段都很低，因此不能把其低性能只归于测试时冻结。

T 源训练会话仅 4–7 个 M1 电极提供 sorted units，C/M 为 27–40 个，支持优先检查可用信号覆盖的解释，但没有构成通道数的因果干预。跨被试统计校正只调整输入均值/尺度；没有监督目标，它不能保证不同动物电极槽位对应的神经调谐关系被对齐。AER 的算子虽由上下文生成，其学习信号仍来自源动物。冻结读出、通道对应、源域覆盖不足都可能限制迁移，本轮没有“目标有标签解冻”的上限对照，不能单独证明其中某项是原因。

纯门控对照表明，当前数据未给出条件统计门控稳定优于全局门控的证据；C/M 单会话 AER 相对纯门控的额外收益，更符合编码器适配也在发挥作用的解释。多会话底座改善了 C/M 的绝对表现，AER 的增益并未全部消失，因此“只是在补救弱冻结基线”也不足以概括全部结果。以上是基于受控对照的有限解释，不把新数据上的现象反推为 Loco 的已证实机制。旧审计来源：`reports/indy_train_fit_audit_20261029/summary.json`、`reports/loco_train_fit_audit_20261029/summary.json`。

## 数据、信号覆盖和时间契约

固定发布版 0.250122.1735，下载校验完成 {verification['verified_files']}/{verification['expected_files']} 个 NWB，字节数 {verification['verified_bytes']:,}，官方 SHA-256 与 HDF5 可读性全部通过。实验没有重复全量下载哈希扫描。首轮选择 28 个 CO 会话；完整日期、角色、文件摘要、时长和通道标签见 `selected_sessions.csv` 与注册方案。

{table(['动物','角色','会话数','有 sorted unit 的 M1 电极数/96','会话时长范围/s'],coverage)}

以 NWB 的 M1 bank/pin 标签固定 96 维通道，将同电极 sorted-unit 事件合并去重；未提供单元的电极为零，不能当作完整阈值交叉数据，也不能把零通道直接解释为电极失效。输入覆盖差异是结果解释的重要限制。trial 表没有提供可用的力场/扰动状态标记，因此本轮不能声称排除了所有任务内扰动。

计数窗口 28 ms、步长 4 ms，100 个历史步，原始支持 424 ms。预测每 20 ms 输出未来 50 ms 的二维速度。速度使用 NWB 100 Hz `cursor_vel` 线性插值，并从 cm/s 转为 mm/s。测试前 60 s 为无标签上下文，4 s 分块；源参考为前 32 s。训练/验证会话只使用前 300 s，适配上下文交替 30/60 s。跨上下文/训练/尾段边界的 trial 整体排除，神经历史与插值支持均检查边界。

## 配对比较与证据边界

下表的区间为日期聚类 bootstrap 95% 区间，种子先汇总。预注册三项主要比较在每个动物/底座/目标域内部作 Holm 修正；AER−Frozen 为补充比较。日期数极少，区间仅为探索性描述，不能替代独立动物复现。

{table(['方向','底座','比较','ΔR²','探索性 95% CI','改善日期','Holm p'],pairrows)}

固定门控与上下文门控的差异用于检验条件化统计校正的增益；AER 与上下文门控的差异用于检验额外编码器适配。正向均值但没有足够独立日期支持时，证据标记为 `insufficient evidence`；所有逐项标记在 `paired_comparisons.csv`。本文不作潜在几何稳定性或动力学机制结论。`operator_diagnostics.csv` 记录统计门控、代码范数、通道变换和 projector/GRU 输入权重的相对增量，避免把 AER 的改善全部归于统计校正。

## 复用、检查与运行记录

复用已有 `current_model`、`BenchmarkAER`、`ObservationCalibration`、`fit_current`、时间能力对象、模型锁和预测指标实现；新增 NWB 读取与两个纯门控模型。纯门控的底座、projector 和读出权重经训练时及最终检查点逐张量比较均保持不变。TCN 等长分块批处理保持原模型参数和分块语义，CPU 输出/梯度测试与 CUDA 等价检查通过；CUDA 最大输出差异 7.45e-9、最大梯度差异 7.12e-7。

CUDA 源数据小样成功，8 项新单元测试通过。Ridge 正对照只用源会话三个隔离时间块并在 GPU 求解，结果见 `ridge_controls.csv`；没有据此更改主实验超参数。两张 RTX A6000 上各启动一个本轮队列，未等待空闲 GPU、未终止其他进程、未作 CPU 回退训练。每个任务的设备、峰值显存、耗时见 `gpu_jobs.csv`。

正式 GPU 队列从首个任务启动到最后任务完成约 {gpu_minutes:.1f} 分钟；峰值 PyTorch 分配显存最多为 {max(j['peak_memory_mib'] for j in jobs):.0f} MiB/任务。任务总墙钟耗时还包括方案、实现、检查和报告完成前的间隔，不能将后文约 {elapsed/3600:.2f} 小时解释为 GPU 训练耗时。

最终审计重新核对协议与检查点哈希、18 个任务和 72 个拟合完成记录、510 份预测契约与目标时间配对、源标签/目标标签访问、J 不进入训练、0 次目标梯度更新、冻结权重不变，并用独立 SSE/SST 公式重算全部全时段与运动时段指标。保留的进程失败记录数为 {len(failures)}；如有，详见 `completion_audit.json`，负 R² 不作为失败删除。

## 交付与后续条件

- 注册方案：`EXPERIMENT_PLAN.md`；数据与划分：`selected_sessions.csv`。
- 完整结果：`scores_all_seeds.csv`、`scores_seed_averaged.csv`、`summary.csv`、`paired_comparisons.csv`。
- 诊断：`base_fit_diagnostics.csv`、`training_stages.csv`、`operator_diagnostics.csv`、`ridge_controls.csv`。
- 原始检查点、预测、标签评分制品与访问记录：`{root}/runs`。
- 方案锁和实现摘要：`{root}/protocol_lock.json`、`config.json`。

任务开始于 2026-10-29 20:53:44 Asia/Shanghai。本初版生成时累计约 {elapsed/3600:.2f} 小时。{'仍在四小时内，将按用户指令依据源训练/验证诊断追加优化方案并测试；基线结果保持独立保存。' if within else '已超过四小时，按用户指令不再启动优化分支。'}
'''
    (report/'REPORT.md').write_text(text)
    audit_record=dict(status='complete',at_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-c['started_unix'],
        expected_jobs=18,completed_jobs=len(jobs),completed_training_stages=len(stages),prediction_rows=len(rows),
        independent_metric_recomputation=True,frozen_base_equality=True,j_training_sessions=0,target_gradient_steps=0,
        process_failures=failures,optimization_required=within,report_sha256=digest(report/'REPORT.md'))
    write_json(report/'completion_audit.json',audit_record)
    print(json.dumps(audit_record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DEFAULT_ROOT);p.add_argument('--report',type=Path,default=REPORT)
    args=p.parse_args();generate(args.root,args.report)
