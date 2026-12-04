"""Presentation-pooled evaluation and reporting for the fixed first-three-session run."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,precision_recall_fscore_support
from .common import save_json,digest,stamp
from .train import scores
from .analysis import Bootstrap
from .report import table,savefig

MAJOR=['accuracy','balanced_accuracy','macro_f1']
CLASS_METRICS=[f'{name}_{k}' for k in range(3) for name in ['precision','recall','f1']]
FLOAT_METRICS=MAJOR+CLASS_METRICS


def sample_info(p:pd.DataFrame,cfg:dict):
    assert p.trial_uid.is_unique
    missing=';'.join(str(k) for k in [0,1,2] if not (p.true_label==k).any())
    return dict(n=len(p),n_groups=p.group_id.nunique(),n0=int((p.true_label==0).sum()),n1=int((p.true_label==1).sum()),n2=int((p.true_label==2).sum()),
        session_ids=';'.join(map(str,sorted(p.session_id.unique()))),dates=';'.join(sorted(p.date.unique())),missing_classes=missing,
        has_missing_classes=bool(missing),small_n=len(p)<cfg['small_group_n'])


def summarize(raw:pd.DataFrame,keys:list[str]):
    rows=[]
    for values,g in raw.groupby(keys,sort=True,dropna=False):
        if not isinstance(values,tuple):values=(values,)
        row=dict(zip(keys,values));first=g.iloc[0]
        for field in ['n','n_groups','n0','n1','n2','session_ids','dates','missing_classes','has_missing_classes','small_n']:row[field]=first[field]
        row['n_seeds']=g.seed.nunique()
        for metric in FLOAT_METRICS:
            row[metric+'_mean']=g[metric].mean();row[metric+'_std']=g[metric].std(ddof=1) if len(g)>1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def compute_metrics(p,cfg):
    out=Path(cfg['output_root']);whole=[];days=[];sessions=[];cms=[]
    for (model,seed),g in p.groupby(['model','seed']):
        row=dict(model=model,seed=seed,**sample_info(g,cfg));row.update(scores(g.true_label.to_numpy(),g.predicted_label.to_numpy()));whole.append(row)
        for scope,parts,target in [('overall',[('all',g)],None),('date',g.groupby('date'),days),('session',g.groupby('session_id'),sessions)]:
            for value,gg in parts:
                result=scores(gg.true_label.to_numpy(),gg.predicted_label.to_numpy())
                if target is not None:
                    r=dict(model=model,seed=seed,**{scope if scope!='session' else 'session_id':value},**sample_info(gg,cfg));r.update(result);target.append(r)
                for i in range(3):
                    for j in range(3):cms.append(dict(model=model,seed=seed,scope=scope,group=str(value),true_label=i,predicted_label=j,count=result[f'cm_{i}{j}']))
    raw_overall=pd.DataFrame(whole);raw_days=pd.DataFrame(days);raw_sessions=pd.DataFrame(sessions)
    raw_overall.to_csv(out/'overall_seed_metrics.csv',index=False);raw_days.to_csv(out/'per_date_seed_metrics.csv',index=False);raw_sessions.to_csv(out/'per_session_seed_metrics.csv',index=False)
    overall=summarize(raw_overall,['model']);daily=summarize(raw_days,['model','date']);session=summarize(raw_sessions,['model','session_id'])
    boot=Bootstrap(cfg)
    for model,g in p.groupby('model'):
        dist=boot.seeds(g)
        for k,m in enumerate(MAJOR):
            lo,hi=np.quantile(dist[:,k],[.025,.975]);overall.loc[overall.model==model,m+'_ci_low']=lo;overall.loc[overall.model==model,m+'_ci_high']=hi
    overall.to_csv(out/'overall_metrics.csv',index=False);daily.to_csv(out/'per_date_metrics.csv',index=False);session.to_csv(out/'per_session_metrics.csv',index=False)
    eq=raw_days.groupby(['model','seed'])[FLOAT_METRICS].mean().reset_index();eq['n_dates']=raw_days.date.nunique();eq.to_csv(out/'equal_date_seed_metrics.csv',index=False)
    eqrows=[]
    for model,g in eq.groupby('model'):
        row=dict(model=model,n_dates=int(g.n_dates.iloc[0]),n_seeds=len(g))
        for m in FLOAT_METRICS:row[m+'_mean']=g[m].mean();row[m+'_std']=g[m].std(ddof=1) if len(g)>1 else np.nan
        eqrows.append(row)
    pd.DataFrame(eqrows).to_csv(out/'equal_date_metrics.csv',index=False)
    cm=pd.DataFrame(cms);cm.to_csv(out/'confusion_matrices.csv',index=False)
    cm.groupby(['model','scope','group','true_label','predicted_label'])['count'].agg(['mean','std']).reset_index().to_csv(out/'confusion_matrices_mean.csv',index=False)
    for scope in ['overall','date','session']:cm[cm.scope==scope].to_csv(out/f'{scope}_confusion_matrices.csv',index=False)
    save_json(out/'metric_conventions.json',dict(class_order=[0,1,2],macro_f1='fixed three labels, missing/zero denominator = 0',balanced_accuracy='mean recall over true classes present in the evaluated subset',
        main_result='metrics recomputed from all pooled test presentations per seed, then seed mean/sample SD',daily_result='pool all presentations by Beijing date per seed, never average session F1',
        equal_date='arithmetic mean of all observed date metrics per seed, including flagged one-presentation dates',seed_std='sample SD, ddof=1; training randomness, not across-date uncertainty',
        bootstrap='2000 connected-logical-group resamples, fixed observed dates and three trained seeds; mean metric across seeds, not an ensemble classifier',
        dummy='one deterministic prior model; SD unavailable rather than pretending three independent runs'))
    return overall,daily,session


def plots(cfg):
    out=Path(cfg['output_root']);figdir=Path(cfg['report_root'])/'figures';figdir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(out/'per_date_seed_metrics.csv');mean=pd.read_csv(out/'per_date_metrics.csv');g=mean[mean.model=='gru'].sort_values('date');dates=pd.to_datetime(g.date)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(14,8),sharex=True)
    for ax,m,title in zip(axes,['accuracy','macro_f1'],['Accuracy','Macro-F1 (fixed classes 0, 1, 2)']):
        for seed,color in zip(cfg['seeds'],['#2166ac','#d95f02','#1b9e77']):
            v=d[(d.model=='gru')&(d.seed==seed)].sort_values('date');ax.plot(pd.to_datetime(v.date),v[m]*100,'o-',alpha=.6,lw=1,color=color,label=f'GRU seed {seed}')
        ax.plot(dates,g[m+'_mean']*100,'ko-',lw=2,label='GRU mean');ax.fill_between(dates,(g[m+'_mean']-g[m+'_std'])*100,(g[m+'_mean']+g[m+'_std'])*100,color='black',alpha=.12,label='± sample SD')
        baseline=d[d.model=='dummy'].sort_values('date');ax.plot(pd.to_datetime(baseline.date),baseline[m]*100,'--',color='#999999',label='Source-prior Dummy')
        unstable=g.has_missing_classes|g.small_n
        for dd in dates[unstable]:ax.axvline(dd,color='#a00000',alpha=.35,lw=1)
        ax.set_ylabel(title+' (%)');ax.set_ylim(-2,102);ax.grid(alpha=.2)
    axes[0].legend(ncol=3,loc='upper right',fontsize=9)
    labels=[f'{r.date[5:]}\nn={r.n}'+(' *' if r.small_n or r.has_missing_classes else '') for r in g.itertuples()]
    axes[-1].set_xticks(dates,labels,rotation=40,ha='right');axes[-1].set_xlabel('Beijing acquisition date (2026); * missing class or n < 20')
    fig.suptitle('Train sessions 1–3; test all later sessions | first 10 seconds only\nSame-day sessions pooled before computing metrics; SD reflects seed randomness',fontsize=12);fig.tight_layout();savefig(fig,figdir/'daily_accuracy_macro_f1')
    c=pd.read_csv(out/'confusion_matrices.csv');cmean=pd.read_csv(out/'confusion_matrices_mean.csv')
    def draw(ax,matrix,title):
        ax.imshow(matrix,cmap='Blues',vmin=0);ax.set_xticks(range(3),['Neg','Neu','Pos']);ax.set_yticks(range(3),['Neg','Neu','Pos']);ax.set_title(title,fontsize=10)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if matrix[i,j]>matrix.max()*.6 else 'black')
        ax.set_xlabel('Predicted');ax.set_ylabel('True')
    fig,axes=plt.subplots(1,5,figsize=(17,3.5))
    for seed,ax in zip(cfg['seeds'],axes[:3]):
        v=c[(c.model=='gru')&(c.scope=='overall')&(c.seed==seed)];draw(ax,v.pivot(index='true_label',columns='predicted_label',values='count').to_numpy(),f'GRU seed {seed}')
    for ax,model in zip(axes[3:],['gru','dummy']):
        v=cmean[(cmean.model==model)&(cmean.scope=='overall')];draw(ax,v.pivot(index='true_label',columns='predicted_label',values='mean').to_numpy(),model+' seed mean')
    fig.suptitle(f'All later-session test presentations, n={int(g.n.sum())}');fig.tight_layout();savefig(fig,figdir/'overall_confusion_matrices')
    for model in ['gru','dummy']:
        fig,axes=plt.subplots(3,4,figsize=(13,9));parts=cmean[(cmean.model==model)&(cmean.scope=='date')]
        for ax,(date,v) in zip(axes.ravel(),parts.groupby('group',sort=True)):
            n=int(g[g.date==date].n.iloc[0]);draw(ax,v.pivot(index='true_label',columns='predicted_label',values='mean').to_numpy(),f'{date}, n={n}'+(' *' if n<20 else ''))
        for ax in axes.ravel()[parts.group.nunique():]:ax.axis('off')
        fig.suptitle(f'{model}: daily confusion matrices (mean counts across available seeds)');fig.tight_layout();savefig(fig,figdir/f'daily_confusion_{model}')
    fig,axes=plt.subplots(3,3,figsize=(13,9))
    for seed,row in zip(cfg['seeds'],axes):
        a=pd.read_csv(out/'fits'/f'seed_{seed}'/'selection'/'history.csv');b=pd.read_csv(out/'fits'/f'seed_{seed}'/'final'/'history.csv');chosen=len(b)
        row[0].plot(a.epoch,a.train_loss,label='train');row[0].plot(a.epoch,a.val_loss,label='internal val');row[0].legend(fontsize=8);row[0].set_ylabel(f'Seed {seed}')
        row[1].plot(a.epoch,a.val_macro_f1);row[1].axvline(chosen,ls='--',color='red');row[1].set_title(f'Chosen epoch = {chosen}')
        row[2].plot(b.epoch,b.train_loss)
        for ax in row:ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    axes[0,0].set_title('Selection cross-entropy');axes[0,2].set_title('Fresh full-source refit loss');fig.tight_layout();savefig(fig,figdir/'training_curves')


def formatted(row,metric):
    value=100*row[metric+'_mean'];sd=row[metric+'_std']
    return f'{value:.2f} ± {100*sd:.2f}' if pd.notna(sd) else f'{value:.2f}（单次）'


def daily_display(d):
    rows=[]
    for _,r in d[d.model=='gru'].sort_values('date').iterrows():
        rows.append({'日期':r.date,'sessions':r.session_ids,'n / 组':f'{int(r.n)}/{int(r.n_groups)}','类别0/1/2':f'{int(r.n0)}/{int(r.n1)}/{int(r.n2)}',
            'Accuracy %':formatted(r,'accuracy'),'Balanced acc. %':formatted(r,'balanced_accuracy'),'Macro-F1 %':formatted(r,'macro_f1'),
            '缺类 / n<20':f'{r.missing_classes if r.has_missing_classes else "无"} / {"是" if r.small_n else "否"}'})
    return pd.DataFrame(rows)


def write_report(cfg):
    out=Path(cfg['output_root']);root=Path(cfg['report_root']);root.mkdir(parents=True,exist_ok=True)
    overall=pd.read_csv(out/'overall_metrics.csv');daily=pd.read_csv(out/'per_date_metrics.csv');session=pd.read_csv(out/'per_session_metrics.csv');equal=pd.read_csv(out/'equal_date_metrics.csv')
    selected=pd.read_csv(out/'selected_epochs.csv');order=pd.read_csv(out/'session_time_order.csv');split=pd.read_csv(out/'split_summary.csv');check=json.loads((out/'leakage_checks.json').read_text());prior=json.loads((out/'dummy_training_prior.json').read_text())
    g=daily[daily.model=='gru'];stable=g[~g.small_n&~g.has_missing_classes].sort_values('macro_f1_mean');best=stable.iloc[-1];worst=stable.iloc[0]
    whole=[]
    for _,r in overall.iterrows():whole.append({'模型':r.model,'测试n':int(r.n),'Accuracy %':formatted(r,'accuracy'),'Balanced acc. %':formatted(r,'balanced_accuracy'),'Macro-F1 %':formatted(r,'macro_f1'),'F1 条件95%CI':f'[{100*r.macro_f1_ci_low:.2f}, {100*r.macro_f1_ci_high:.2f}]'})
    eq=[]
    for _,r in equal.iterrows():eq.append({'模型':r.model,'日期数':int(r.n_dates),'Accuracy %':formatted(r,'accuracy'),'Balanced acc. %':formatted(r,'balanced_accuracy'),'Macro-F1 %':formatted(r,'macro_f1')})
    ss=[]
    for _,r in session[session.model=='gru'].iterrows():ss.append({'session':r.session_id,'日期':r.dates,'n / 组':f'{int(r.n)}/{int(r.n_groups)}','类别0/1/2':f'{int(r.n0)}/{int(r.n1)}/{int(r.n2)}','Accuracy %':formatted(r,'accuracy'),'Balanced acc. %':formatted(r,'balanced_accuracy'),'Macro-F1 %':formatted(r,'macro_f1')})
    perclass=[]
    for _,r in g.sort_values('date').iterrows():
        row={'日期':r.date}
        for c in range(3):row[f'类别{c} P / R / F1 %']=' / '.join(formatted(r,f'{m}_{c}') for m in ['precision','recall','f1'])
        perclass.append(row)
    dummy_days=daily[daily.model=='dummy'];dd=[]
    for _,r in dummy_days.iterrows():dd.append({'日期':r.date,'n':int(r.n),'Accuracy %':100*r.accuracy_mean,'Balanced acc. %':100*r.balanced_accuracy_mean,'Macro-F1 %':100*r.macro_f1_mean})
    raw=pd.read_csv(out/'overall_seed_metrics.csv');finals=pd.DataFrame([json.loads((out/'fits'/f'seed_{s}'/'final'/'complete.json').read_text()) for s in cfg['seeds']])
    epoch_table=selected[['seed','n_train','n_val','epochs_executed','selected_epoch','best_val_macro_f1']].copy();epoch_table['refit_n']=finals.n_train.to_numpy();epoch_table['refit_epochs']=finals.epochs_executed.to_numpy()
    text=f'''# GRU：前三个 session 训练、后续 session 测试

运行 `{cfg['run_id']}`，报告时间 {stamp()}。三个 seed 的内部选 epoch 与最终重训均已完成，之后统一评估固定测试集。原数据、原实验配置/结果保持不变。

## 结论与范围

这是视频刺激类别解码实验，仅使用每次呈现的前 10 秒 EEG（59 通道、200 Hz、微伏/100），不是主观情绪识别，也不是完整 trial 全时长模型。训练来源为按真实时间排序的 session {check['source_sessions']}，测试为 {check['test_sessions']}。主结果按所有测试呈现合并计算。

在样本量≥20且类别齐全的测试日期中，macro-F1 点估计较高的是 **{best.date}：{formatted(best,'macro_f1')}%（n={int(best.n)}）**，较弱的是 **{worst.date}：{formatted(worst,'macro_f1')}%（n={int(worst.n)}）**。这是描述性排序，不据此回调模型。小样本日期另行标记，不将其高分或低分当主要结论。逐日波动也不直接说明神经动力学漂移。

既有基线已经评估过这些记录，本次是事前固定的新划分实验，不称全新未见数据上的前瞻确认。身份字段没有经独立核实，不作跨被试泛化解释。

## 时间顺序、分组和固定划分

session 以最早 EEG `start_time` 排序，并核对 event_start_time 和 recording_start_time，三者顺序一致。逐呈现时间统一转换为 Asia/Shanghai 日期。下表为全部 session，原始时间上下界见 session_time_order.csv。

{table(order[['chronological_rank','session_id','role','dates','n','n_groups','n0','n1','n2']])}

{table(split[split.session_id=='all'][['role','n','n_groups','n0','n1','n2','dates']])}

同 video_id 或 (session_id, trial_id) 的重复关系取连通分组。source/test 重叠组剔除数量为 {check['excluded_source_presentations']}；如存在则只从 source 移除，保留 test，名单保存在 excluded_presentations.csv。实际全部分区的 trial_uid、group_id、video_id 和逻辑 trial 重叠均为 0。全部后续 session 的呈现保持在 test。

训练/测试共享日期：**{check['shared_source_test_dates']}**。最后一个 source 呈现结束为 {check['source_last_time']}；最早 test 呈现开始为 {check['test_first_time']}。因此测试在实际呈现时间上较晚，但本实验**不是严格日期互斥**。同一天多个测试 session 合并，跨日期 session 则按呈现日期拆分。

## 训练与隔离

复用原 GRU：单向、单层、hidden_size=64，输入 B×2000×59，时间均值池化、线性三分类，共 24,195 参数；每 trial 重置 hidden state。Adam lr=1e-3、batch=32、clip=5、weight_decay=0；无 AMP/TF32、无额外超参搜索、无目标域统计量校准。原 CAR/滤波不重复，全部 59 通道保留。缓存与原 HDF5 的 `data[:, :2000]/100` 全量逐值核对一致。

内部 train/val 按 group 的“类别 × session 集合”分层，固定 split seed={cfg['split_seed']}，三个模型 seed 共用同一划分。每 seed 最多 100 epochs，patience=15，内部 val Macro-F1 严格改善时保存，平局取最早 epoch。之后重新设原 seed，从随机初始权重重训全部合格 source，严格运行选定 epoch 数。最终重训不做验证、早停或测试择优。

{table(epoch_table,4)}

各 seed 的 selection 与 final 的初始权重 SHA256 一致，证明 final 是新初始化而不是接续已训练权重。三份 final checkpoint 全部完成后写 training_seal.json，测试推理开始时间晚于该封存；预测结果没有用于选择 epoch、seed、超参或筛选。内部训练/最终重训 GPU 张量只含合格 source，测试输入到评估阶段才送入模型。

内部选择累计耗时 {selected.fit_seconds.sum():.2f} 秒，最终重训累计 {finals.fit_seconds.sum():.2f} 秒（单张 RTX A6000 的进程计时，详见环境记录）。全部日志和优化器/RNG/最后 epoch checkpoint 均保留，支持中断恢复。预检使用内部训练数据，loss 下降与 trial 状态重置检查通过。

## 整体测试指标：主结果

这里先合并全部 {int(overall.n.iloc[0])} 次测试呈现，再逐 seed 计算指标；不是日期/session 分数的简单平均。数值为百分比，± 为三个训练 seed 的样本标准差（ddof=1）。Dummy 是一次确定性拟合，没有伪造三个 seed。

{table(pd.DataFrame(whole))}

每个 seed 的原始比例指标：

{table(raw[['model','seed','n','accuracy','balanced_accuracy','macro_f1']],4)}

整体每类 precision/recall/F1 的 seed 均值和 SD 也保存在 overall_metrics.csv；各 seed 混淆矩阵与均值图如下。

![整体混淆矩阵](figures/overall_confusion_matrices.png)

## 等权日期平均：辅助汇总

先在各日合并呈现计算每个 seed 的指标，再等权平均所有观察日期，最后汇总 seed 均值和 SD。与主结果的统计权重不同；**包括只有 1 次呈现的 10 月 30 日，该日与大样本日期同权，因而此汇总更不稳定。** 不以它替代主结果。

{table(pd.DataFrame(eq))}

## 完整每日结果

同日所有 test session 先合并，按当日标签/预测直接重算 F1；不同 session 的 F1 没有被平均。表中组数为连通逻辑 trial 组；类别顺序 0/1/2 为 negative/neutral/positive。n<20 与缺类分别标记。组数在当前子集内计数：跨日期重复组可出现在多个日表中，所以每日组数之和不必等于全测试组数；整体 bootstrap 仍将同组全部呈现一起抽样。

{table(daily_display(daily))}

![每日 Accuracy 和 Macro-F1](figures/daily_accuracy_macro_f1.png)

每日每类 precision / recall / F1（各项均为百分比，均值 ± seed SD）：

{table(pd.DataFrame(perclass))}

![每日 GRU 混淆矩阵](figures/daily_confusion_gru.png)

## 逐 session 结果

每个 session 的所有日期呈现合并，独立计算指标。每类指标、缺类和小样本标记均完整保存在 per_session_metrics.csv。

{table(pd.DataFrame(ss))}

## Dummy 基线

训练类别先验来自全部合格 source：classes={prior['classes']}，概率={prior['probabilities']}；输出 argmax 训练多数类（平局按固定类别顺序）。不使用任何 test 标签拟合。每日结果如下，完整每类指标在同一 per_date_metrics.csv 的 dummy 行。

{table(pd.DataFrame(dd),2)}

![每日 Dummy 混淆矩阵](figures/daily_confusion_dummy.png)

## 指标约定与解释边界

- Macro-F1 固定包含 [0,1,2] 三类；未出现类别与零分母的 precision/recall/F1 按原流程记 0。Balanced Accuracy 平均当前子集中真实存在类别的 recall。因此只有 1 类的小组可能 Accuracy/Balanced Accuracy 很高而三类 Macro-F1 只有其三分之一；该组不是稳定的三分类证据。
- Seed SD 只反映三个随机训练实例的差异，不是跨日期置信区间，也不是独立被试统计。
- 整体 95% bootstrap 区间沿用 2000 次连通逻辑组抽样，重复呈现同进同出；只条件于当前测试日期和三个已训练模型，不覆盖新日期总体不确定性。它平均 seed 指标，不是平均概率集成模型。
- 视频集合、顺序、录制条件、坏道和日期/session 可能共同变化；观察到的分数波动不能直接解释成神经动力学漂移。标签表示视频刺激类别，不是主观情绪评分。
- 没有删掉表现较弱的日期、seed 或坏道。小样本/缺类日仍保留在完整输出与整体预测中，仅标记其解释限制。

## 验证与交付

三次内部选 epoch、三次最终重训、Dummy 与全部后续 session 评估完成。训练阶段未报告失败或非有限 loss。准备阶段与最终审计的控制台打印曾因 NumPy 整数 JSON 序列化报错，分别修复后重新准备/汇总；机器审计文件已成功写入，数据、训练与预测未受影响，早期日志保留。3 项新协议合同测试覆盖真实时间排序/固定内部划分、跨边界重复仅移除来源侧，以及每日 F1 必须由合并预测重算。全部 1,021 个原始文件 SHA256 与所有缓存切片核验通过。

最终模型重新构建并从 checkpoint 加载，用不同 batch size 回放预测；指标、每日合并方式、混淆矩阵用 sklearn 独立重算；epoch 选择及从头重训由完整日志/初始权重哈希核对。完成审计见 COMPLETION_AUDIT.json。正式训练曲线如下：

![训练曲线](figures/training_curves.png)

配置：`configs/emotion_video_baselines/gru_first3_sessions.json`。代码入口：`src/emotion_video_baselines/first_three_sessions.py`；统计与报告：`first_three_sessions_report.py`。原基线代码仅被导入，原输出目录不写入。

```bash
cd '/home/liudemao/work project'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ./run.sh -m unittest tests.emotion_video_baselines.test_first_three -v
./run.sh -m src.emotion_video_baselines.first_three_sessions prepare
# 检查 GPU0 空闲后运行；已完成阶段跳过，未完成阶段读取 last.pt 恢复。
tmux new-session -d -s emotion_gru_first3 -c '/home/liudemao/work project' 'bash src/emotion_video_baselines/run_first_three_sessions.sh run'
# 只重建表/图/报告，不重训：
./run.sh -m src.emotion_video_baselines.first_three_sessions analyze
```

输出目录：`{out.resolve()}`。报告目录：`{root.resolve()}`。

主要交付：config.json、session_time_order.csv、split_manifest.csv、split_summary.csv、leakage_checks.json、excluded_presentations.csv、selected_epochs.csv、fits/seed_*/selection/ 与 final/、predictions.csv、overall_metrics.csv、overall_seed_metrics.csv、per_date_metrics.csv、per_date_seed_metrics.csv、per_session_metrics.csv、per_session_seed_metrics.csv、equal_date_metrics.csv、confusion_matrices.csv、overall_confusion_matrices.csv、date_confusion_matrices.csv、training_seal.json、checkpoint_replay.json、COMPLETION_AUDIT.json。图片提供 PNG 和 PDF。
'''
    (root/'REPORT.md').write_text(text,encoding='utf-8')
    (root/'DAILY_TABLE.md').write_text(table(daily_display(daily)),encoding='utf-8')


def audit(cfg):
    from .first_three_sessions import check_lock,make_assignment
    out=Path(cfg['output_root']);check_lock(cfg);d=pd.read_csv(out/'split_manifest.csv');p=pd.read_csv(out/'predictions.csv');test=d[d.split=='test'];source=d[d.split=='source']
    reconstructed,_,_,checks=make_assignment(pd.read_csv(Path(cfg['data_root'])/'trials.csv'),cfg)
    for field in ['split','internal_split','group_id','date']:
        pd.testing.assert_series_equal(d.set_index('trial_uid')[field].sort_index(),reconstructed.set_index('trial_uid')[field].sort_index())
    seal=json.loads((out/'training_seal.json').read_text());started=json.loads((out/'evaluation_started.json').read_text())
    assert pd.Timestamp(started['started_at'])>pd.Timestamp(seal['created_at'])
    assert started['training_seal_sha256']==digest(out/'training_seal.json')
    for seed in cfg['seeds']:
        selection=json.loads((out/'fits'/f'seed_{seed}'/'selection'/'complete.json').read_text());final=json.loads((out/'fits'/f'seed_{seed}'/'final'/'complete.json').read_text())
        h=pd.read_csv(out/'fits'/f'seed_{seed}'/'selection'/'history.csv');hf=pd.read_csv(out/'fits'/f'seed_{seed}'/'final'/'history.csv')
        assert int(h.loc[h.val_macro_f1.idxmax(),'epoch'])==selection['selected_epoch']==final['selected_epoch']==len(hf)
        assert selection['initial_state_sha256']==final['initial_state_sha256']
        assert final['n_train']==len(source) and final['n_val']==0 and selection['n_train']+selection['n_val']==len(source)
        assert seal['final_checkpoints'][str(seed)]==digest(out/'fits'/f'seed_{seed}'/'final'/'checkpoint.pt')
    expected_seed={'gru':cfg['seeds'],'dummy':[0]}
    for model,seeds in expected_seed.items():
        for seed in seeds:
            q=p[(p.model==model)&(p.seed==seed)];assert q.trial_uid.is_unique and set(q.trial_uid)==set(test.trial_uid)
            aligned=q.merge(test[['trial_uid','label','video_id','date','group_id','session_id']],on='trial_uid',suffixes=('','_expected'),validate='one_to_one')
            assert (aligned.true_label==aligned.label).all()
            for key in ['video_id','date','group_id','session_id']:assert (aligned[key]==aligned[key+'_expected']).all()
            probs=q[['prob_0','prob_1','prob_2']].to_numpy();assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-6)
            np.testing.assert_array_equal(probs.argmax(1),q.predicted_label)
    count=0
    for scope,file in [('overall','overall_seed_metrics.csv'),('date','per_date_seed_metrics.csv'),('session','per_session_seed_metrics.csv')]:
        rows=pd.read_csv(out/file)
        for _,r in rows.iterrows():
            q=p[(p.model==r.model)&(p.seed==r.seed)]
            if scope=='date':q=q[q.date==r.date]
            if scope=='session':q=q[q.session_id==r.session_id]
            y=q.true_label.to_numpy();pred=q.predicted_label.to_numpy();assert len(q)==r.n and q.group_id.nunique()==r.n_groups
            # Confusion-based balanced accuracy avoids irrelevant sklearn warnings for absent classes.
            cm=confusion_matrix(y,pred,labels=[0,1,2]);support=cm.sum(1);recall=np.divide(np.diag(cm),support,out=np.zeros(3,dtype=float),where=support>0)
            expected=[accuracy_score(y,pred),float(recall[support>0].mean()),f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)]
            for name,value in zip(MAJOR,expected):assert abs(r[name]-value)<1e-12
            pr,rc,f1,_=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
            for k in range(3):
                for name,arr in [('precision',pr),('recall',rc),('f1',f1)]:assert abs(r[f'{name}_{k}']-arr[k])<1e-12
                for j in range(3):assert r[f'cm_{k}{j}']==cm[k,j]
            count+=1
        keys=['model']+(['date'] if scope=='date' else ['session_id'] if scope=='session' else [])
        recomputed=summarize(rows,keys);saved=pd.read_csv(out/({'overall':'overall_metrics.csv','date':'per_date_metrics.csv','session':'per_session_metrics.csv'}[scope]))
        for field in [m+suffix for m in FLOAT_METRICS for suffix in ['_mean','_std']]:np.testing.assert_allclose(recomputed[field],saved[field],atol=1e-12,equal_nan=True)
    prior=np.bincount(source.label,minlength=3)/len(source);dummy=p[p.model=='dummy'];np.testing.assert_allclose(dummy[['prob_0','prob_1','prob_2']],np.tile(prior,(len(dummy),1)),atol=1e-12)
    eq=pd.read_csv(out/'equal_date_seed_metrics.csv');daily=pd.read_csv(out/'per_date_seed_metrics.csv')
    for _,r in eq.iterrows():
        gg=daily[(daily.model==r.model)&(daily.seed==r.seed)]
        for m in MAJOR:assert abs(gg[m].mean()-r[m])<1e-12
    replay=json.loads((out/'checkpoint_replay.json').read_text());assert replay['status']=='passed' and len(replay['fits'])==3
    for r in replay['fits']:assert r['checkpoint_sha256']==seal['final_checkpoints'][str(r['seed'])]
    for file in ['REPORT.md','figures/daily_accuracy_macro_f1.png','figures/overall_confusion_matrices.png','figures/daily_confusion_gru.png','figures/daily_confusion_dummy.png','figures/training_curves.png']:assert (Path(cfg['report_root'])/file).is_file()
    result=dict(status='passed',created_at=stamp(),source_sessions=checks['source_sessions'],test_sessions=checks['test_sessions'],n_source=len(source),n_test=len(test),test_groups=test.group_id.nunique(),
        selection_fits=3,final_fits=3,dummy_fits=1,prediction_rows=len(p),test_dates=test.date.nunique(),test_sessions_count=test.session_id.nunique(),
        independent_metric_rows_verified=count,all_source_test_group_overlaps=0,epoch_selection_and_fresh_refit_verified=True,all_models_sealed_before_test=True,
        checkpoint_replay_max_abs_error=max(r['max_probability_abs_difference'] for r in replay['fits']),source_raw_files_verified=1021,shared_source_test_dates=checks['shared_source_test_dates'],missing=[],training_failures=[],
        engineering_note='Console NumPy-int JSON serialization errors in preparation and audit logging corrected; valid serialized artifacts preserved, preparation/summary re-run. No failed formal fit.')
    save_json(out/'COMPLETION_AUDIT.json',result);save_json(Path(cfg['report_root'])/'COMPLETION_AUDIT.json',result);print((out/'COMPLETION_AUDIT.json').read_text(),flush=True)


def analyze(cfg):
    out=Path(cfg['output_root']);assert (out/'evaluation_complete.json').exists();p=pd.read_csv(out/'predictions.csv')
    compute_metrics(p,cfg);plots(cfg);write_report(cfg);audit(cfg)
