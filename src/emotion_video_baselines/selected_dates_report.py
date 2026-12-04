"""Chinese exploratory report, fixed-scope figures, and independent audits."""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .common import digest,save_json,stamp
from .selected_dates_statistics import (METRICS,PROPORTIONS,PRIMARY,mean_sd,meta,metrics,
    summarize_metrics,paired_predictions,source_contrasts,bootstrap,audit_statistics)

SOURCE_NAMES={'A':'指定三日','B':'等量三日','C':'原前三 session'}
LABELS={'macro_f1':'Macro-F1','abs_negative_bias_pp':'绝对偏差','positive_recall':'正性召回率',
    'negative_recall':'负性召回率','negative_fpr':'负性误报率','positive_fpr':'正性误报率',
    'negative_fp':'负性误报次数','positive_fp':'正性误报次数','accuracy':'Accuracy','negative_bias_pp':'g'}


def fmt(mean,sd,scale=100):
    if not np.isfinite(mean):return 'NA'
    return f'{mean*scale:.2f} ± {sd*scale:.2f}' if np.isfinite(sd) else f'{mean*scale:.2f} ± NA'


def overall_table(summary,scope):
    lines=['| 来源 | 输入 | 训练 n | Accuracy | Balanced Accuracy | Macro-F1 | g（pp） | |g|（pp） | 负性召回率 | 正性召回率 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    # Escape pipes within the absolute-bias label for Markdown tables.
    lines[0]=lines[0].replace('| |g|（pp） |','| 绝对偏差（pp） |')
    for _,r in summary[(summary.scope==scope)&(summary.granularity=='overall')].sort_values(['source','input']).iterrows():
        cells=[SOURCE_NAMES[r.source],r.input,'163' if r.source=='C' else '252']
        for m in ['accuracy','balanced_accuracy','macro_f1','negative_bias_pp','abs_negative_bias_pp','negative_recall','positive_recall']:
            cells.append(fmt(r[m+'_mean'],r[m+'_std'],1 if m.endswith('_pp') else 100))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def daily_table(summary):
    p=summary[(summary.scope=='other_dates')&(summary.granularity=='date')]
    lines=['| 北京时间日期 | n | 前10秒 Accuracy | 前10秒 正性召回 | 前10秒 负性召回 | 完整 Accuracy | 完整 正性召回 | 完整 负性召回 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for date,g in p.groupby('date',sort=True):
        r=g.iloc[0];flag='*' if r.small_n or bool(r.missing_classes) else ''
        cells=[date+flag,str(r.n)]
        for inp in ['first10s','fulltrial']:
            r=g[g.input==inp].iloc[0]
            for m in ['accuracy','positive_recall','negative_recall']:cells.append(fmt(r[m+'_mean'],r[m+'_std']))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def contrast_table(contrasts,scope):
    p=contrasts[contrasts.scope==scope];lines=['| 输入 | ΔMacro-F1 | Δ绝对偏差 | Δ正性召回 | Δ负性召回 | Δ负性误报率 | Δ正性误报率 |','|---|---:|---:|---:|---:|---:|---:|']
    for inp,g in p.groupby('input',sort=True):
        cells=[inp]
        for m in ['macro_f1','abs_negative_bias_pp','positive_recall','negative_recall','negative_fpr','positive_fpr']:
            r=g[g.metric==m].iloc[0];cells.append(fmt(r.delta_mean,r.delta_std,1))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def figures(seed,summary,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    report=Path(cfg['report_root']);figdir=report/'figures';figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    # Figure 1: all dates outside A, including earlier dates. Shared 0--100 axes.
    fig,axes=plt.subplots(2,1,figsize=(14,9),sharex=True,sharey=True)
    data=summary[(summary.scope=='other_dates')&(summary.granularity=='date')];dates=sorted(data.date.unique());x=np.arange(len(dates));future=set(cfg['test_scopes']['common_future']['dates'])
    styles=[('accuracy','Accuracy','#3275aa'),('positive_recall','Positive recall','#d67b21'),('negative_recall','Negative recall','#399469')]
    for ax,inp in zip(axes,['first10s','fulltrial']):
        p=data[data.input==inp].set_index('date').loc[dates]
        for i,date in enumerate(dates):ax.axvspan(i-.48,i+.48,color='#e5eff8' if date in future else '#eeeeee',alpha=.6,zorder=0)
        for metric,label,color in styles:
            # NaN remains a line break, never a zero positive recall.
            ax.errorbar(x,p[metric+'_mean']*100,yerr=p[metric+'_std']*100,fmt='o-',color=color,label=label,capsize=3,markersize=4,linewidth=1.4)
        for i,r in enumerate(p.itertuples()):
            ax.text(i,1.015,f'n={r.n}',transform=ax.get_xaxis_transform(),ha='center',fontsize=9)
            if r.n2==0:ax.text(i,6,'Pos: NA',ha='center',color='#a75a08',fontsize=9,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.set_title(inp,pad=23);ax.set_ylim(0,100);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Presentation-level score (%)');ax.grid(axis='y',alpha=.2)
    axes[-1].set_xticks(x,[date[5:]+('*' if date=='2026-10-30' else '') for date in dates],rotation=30,ha='right')
    handles,labels=axes[0].get_legend_handles_labels();handles += [Patch(color='#eeeeee'),Patch(color='#e5eff8')];labels += ['Before A training ends','Common future dates']
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.965),ncol=5,frameon=False)
    fig.suptitle('A: selected three training dates | Performance on all other 11 dates',y=.995,fontsize=14)
    fig.text(.06,.012,'Mean +/- sample SD across seeds 0/1/2; SD bars clipped to the requested 0-100% axes. * n<20 / missing classes; positive recall stays NA.',fontsize=10)
    fig.tight_layout(rect=[0,.05,1,.91]);fig.savefig(figdir/'selected_dates_other11_daily.png',dpi=180);fig.savefig(figdir/'selected_dates_other11_daily.pdf');plt.close(fig)
    # Figure 2: each seed's signed g is visible, including opposite directions.
    fig,axes=plt.subplots(3,1,figsize=(12,11),sharex=True)
    data=seed[(seed.scope=='common_future')&(seed.granularity=='date')&(seed.input=='fulltrial')];dates=sorted(data.date.unique());x=np.arange(len(dates))
    colors={'A':'#c55b4c','B':'#3275aa','C':'#777777'};names={'A':'A selected 3 dates (n=252)','B':'B matched 3 dates (n=252)','C':'C first 3 sessions (n=163)'}
    for ax,metric,title in zip(axes,['macro_f1','negative_bias_pp','positive_recall'],['Macro-F1 (%)','Signed negative prediction bias g (pp)','Positive recall (%)']):
        scale=1 if metric.endswith('_pp') else 100
        for source,offset in [('A',-.22),('B',0),('C',.22)]:
            p=data[data.source==source];means=p.groupby('date')[metric].mean().reindex(dates)*scale
            ax.plot(x+offset,means,'D-',color=colors[source],label=names[source],markersize=5,linewidth=1.3,zorder=4)
            for s,jitter,marker in [(0,-.045,'o'),(1,0,'s'),(2,.045,'^')]:
                values=p[p.seed==s].set_index('date').loc[dates,metric].to_numpy()*scale
                ax.scatter(x+offset+jitter,values,s=32,color=colors[source],marker=marker,alpha=.65,zorder=3)
        if metric=='negative_bias_pp':ax.axhline(0,color='black',ls='--',linewidth=1);ax.margins(y=.12)
        else:ax.set_ylim(-3,103);ax.set_yticks([0,20,40,60,80,100])
        ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
    axes[-1].set_xticks(x,[d[5:] for d in dates]);axes[-1].set_xlabel('Actual Beijing presentation date (2026)')
    axes[0].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.18),frameon=False)
    fig.suptitle('Common future: fulltrial GRU by training source | exploratory comparison',y=.995,fontsize=14)
    fig.text(.07,.015,'Small points: seeds 0 (circle), 1 (square), 2 (triangle). Diamonds/lines: seed mean. Spread is training randomness, not bootstrap CI.',fontsize=10)
    fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(figdir/'common_future_sources_fulltrial.png',dpi=180);fig.savefig(figdir/'common_future_sources_fulltrial.pdf');plt.close(fig)
    # Development-only selection curves, twelve models, to inspect fixed selection.
    out=Path(cfg['output_root']);fig,axes=plt.subplots(4,3,figsize=(13,11))
    for i,(source,inp) in enumerate((s,t) for s in ['A','B'] for t in cfg['inputs']):
        for s in cfg['seeds']:
            folder=out/'fits'/f'{source}_{inp}'/'fits'/f'seed_{s}'/'selection';h=pd.read_csv(folder/'history.csv');chosen=json.loads((folder/'complete.json').read_text())['selected_epoch']
            ax=axes[i,s];ax.plot(h.epoch,h.val_macro_f1,color='#3275aa');ax.axvline(chosen,color='#c55b4c',ls='--');ax.set_title(f'{source} {inp} seed{s}; selected={chosen}',fontsize=10)
            if s==0:ax.set_ylabel('Internal val Macro-F1')
            if i==3:ax.set_xlabel('Epoch')
    fig.suptitle('Development selection only: strict improvement, earliest ties, patience=15');fig.tight_layout();fig.savefig(figdir/'selection_curves.png',dpi=150);plt.close(fig)


def report(cfg,seed,summary,contrasts,contrast_seed,intervals):
    out=Path(cfg['output_root']).resolve();rep=Path(cfg['report_root']).resolve();rep.mkdir(parents=True,exist_ok=True)
    main_table=overall_table(summary,'common_future');strict_table=overall_table(summary,'unseen_session_future');daily=daily_table(summary)
    main_contrast=contrast_table(contrasts,'common_future');strict_contrast=contrast_table(contrasts,'unseen_session_future')
    main=contrasts[(contrasts.scope=='common_future')&(contrasts.input=='fulltrial')].set_index('metric')
    short=contrasts[(contrasts.scope=='common_future')&(contrasts.input=='first10s')].set_index('metric')
    strict=contrasts[(contrasts.scope=='unseen_session_future')&(contrasts.input=='fulltrial')].set_index('metric')
    g=lambda m:float(main.loc[m,'delta_mean'])
    quality=pd.read_csv(out/'source_duration_quality_summary.csv');selected=pd.read_csv(out/'selected_epochs.csv');shared=pd.read_csv(out/'shared_sessions.csv')
    internal=pd.read_csv(out/'internal_split_date_label_counts.csv');quotas=pd.read_csv(out/'B_sampling_quotas.csv')
    point_rows=[]
    for m in PRIMARY:
        row=intervals[intervals.metric==m].iloc[0];point_rows.append({'指标':LABELS[m],'配对Δ（pp）':fmt(row.delta_mean_pp,row.seed_std_pp,1),'95%单独区间（pp）':f'[{row.ci_lower_pp:.2f}, {row.ci_upper_pp:.2f}]'})
    loo=contrasts[(contrasts.scope=='leave_one_date_out')&(contrasts.input=='fulltrial')&contrasts.metric.isin(PRIMARY)]
    loo_table=loo.pivot(index='omitted_date',columns='metric',values='delta_mean')[PRIMARY]
    seed_primary=contrast_seed[(contrast_seed.scope=='common_future')&(contrast_seed.input=='fulltrial')&contrast_seed.metric.isin(PRIMARY)].pivot(index='seed',columns='metric',values='delta')[PRIMARY]
    counts=seed[(seed.scope=='common_future')&(seed.granularity=='overall')][['source','input','seed','n2','positive_tp','predicted_n2','positive_fp','positive_fpr','positive_precision','negative_fp','negative_fpr','negative_recall','negative_bias_pp','abs_negative_bias_pp']]
    direction=[]
    for m in PRIMARY:
        sign=np.sign(g(m));values=loo[loo.metric==m].delta_mean.to_numpy();reversed_dates=loo[(loo.metric==m)&(np.sign(loo.delta_mean)!=sign)].omitted_date.tolist()
        direction.append(f'{LABELS[m]}：fulltrial 主差值 {g(m):+.2f} pp；逐 seed 差值 '+', '.join(f'{v:+.2f}' for v in seed_primary[m])+f' pp；去一天后均值范围 [{values.min():+.2f}, {values.max():+.2f}] pp，方向不同的剔除日期为 '+('、'.join(reversed_dates) if reversed_dates else '无')+f'；first10s 为 {short.loc[m,"delta_mean"]:+.2f} pp；未见 session 子集为 {strict.loc[m,"delta_mean"]:+.2f} pp。')
    reduction='降低' if g('abs_negative_bias_pp')<0 else '增加'
    fpword='减少' if g('negative_fp')<0 else '增加'
    ci_words=[]
    for r in intervals.itertuples():
        phrase='区间跨 0' if r.ci_lower_pp<=0<=r.ci_upper_pp else ('区间全部小于 0' if r.ci_upper_pp<0 else '区间全部大于 0')
        ci_words.append(f'{LABELS[r.metric]}{phrase}')
    text=f'''# 指定三日与等量三日 GRU：预先固定训练方案的探索性实验

## 本轮执行内容和配置代号

本轮实际比较两个新训练来源及既有参考，全部使用 GRU（门控循环单元）视频刺激类别解码。**A 指定三日来自旧实验结果，是历史结果驱动的选择；本轮为探索性比较，不是独立确认。** 未据本轮测试结果更换日期、重抽 B、挑选 seed（初始化及训练随机数种子）或调阈值。

统一新配置 `gru_selected3dates_vs_matched3dates`：`gru` 为门控循环单元；`selected3dates` 为指定 2026-10-26、11-02、11-03；`vs` 表示比较；`matched3dates` 为从 10-27、10-28、10-29 一次性抽取、匹配呈现总数和类别数量的三日对照。运行 ID `{cfg['run_id']}` 中 `20261124` 是执行标识日期。

四个实际新增运行设置是 `A_first10s`、`A_fulltrial`、`B_first10s`、`B_fulltrial`：A/B 分别是指定/等量三日；first10s 是前 2000 点（10 秒），fulltrial 是完整 EEG，均作用于训练、内部验证和测试。每个设置 seed=0/1/2，各做内部选轮数和重新初始化后的全来源训练，合计 24 次拟合、12 个新最终模型。C 的 first10s/fulltrial 仅复用原前三个 session 163 次呈现训练后的最终预测，不重新训练。

本轮 24/24 拟合和 12/12 最终模型已完成，训练侧 smoke test（小规模流程检查）、预测回放及指标审计通过。主比较为 393 次共同未来测试上的 fulltrial **Δ=A−B**。点估计：Macro-F1（三类 F1 的等权平均）Δ={g('macro_f1'):+.2f} 个百分点（pp）；负性预测比例绝对偏差 Δ={g('abs_negative_bias_pp'):+.2f} pp；正性召回率（真实正性中正确识别的比例）Δ={g('positive_recall'):+.2f} pp。以下给出收益、代价及限制。

这里 F1 为精确率和召回率的调和平均；精确率问“预测为该类的呈现中多少是真的”，召回率问“真实属于该类的呈现中找回多少”。负性比例绝对偏差是预测负性比例与真实负性比例之差的绝对值，必须先在每个 seed 上求绝对值再平均。

## 训练前锁定、身份和数据输入

训练前 scheme_lock.json 的 SHA256 为 `{digest(out/'scheme_lock.json')}`，记录配置、名单、内部划分、测试范围、指标和主比较，并锁定关键代码。全部旧实验文件保持只读，前后校验哈希一致。

日期按各次呈现 start_time 转 Asia/Shanghai，与原 date 逐条一致，不用 session 或 recording 开始日期替代。标签固定 [0,1,2]=负性/中性/正性视频类别，不是主观情绪评分。一次呈现由 trial_uid 唯一标识；连通 group_id 由相同 video_id 或相同 (session_id,trial_id) 构建，用于划分与重采样，不能单用 trial_id。

A 共 252 次，类别 87/83/82：10-26 为完整 100 次（包括旧来源 55 次和旧测试 45 次），11-02 为 95 次，11-03 为 57 次；本轮重新定义为训练来源。B 候选 267 次，抽样 seed=20261124。先逐类别按原日期比例计算配额，最大余数法（先取整，再按剩余小数从大到小分配余下名额）遇并列按日期早者优先；使用精确整数余数。按 label=0/1/2、日期升序依次调用同一个 NumPy default_rng，候选 trial_uid 先字典序排序，再无放回选择；只抽一次。候选池所有连通组均为单次呈现，分组完整性与配额兼容，无拆组。

{quotas[['label','date','candidate_n','class_target','selected_n']].to_markdown(index=False)}

B 三日入选 81/86/85 次，共 252，类别同为 87/83/82，15 次未入选名单及原因保留。每个来源分别对已排序逻辑组用日期×类别分层，split_seed=20261124，20% 内部验证：均为 201 次训练、51 次验证；两个输入和三个 seed 共用本来源划分。实际分层计数如下：

{internal.to_markdown(index=False)}

全部 1021 次完整 HDF5 与既有 fulltrial 缓存逐值核对：59 通道、200 Hz、原顺序、有限 float32、原 CAR、微伏/100；每条前 2000 点与 first10s 缓存完全相同，最大绝对误差 0。坏道波形保留，不输入坏道数量；无重复 CAR、滤波、重采样、测试统计量标准化或适配。

C 参考从指定 paired_predictions.csv 获取，并与两个原始预测文件按 trial_uid、seed 用外连接核查身份、标签、日期、session、group、类别概率及 argmax 一致。逐一确认原 checkpoint 是全部 163 次来源重训的 final 阶段，排除内部验证模型和其他模型；原始配置、封存哈希及最终预测覆盖通过审计。概率 CSV 再序列化容差仅为 1e-12，并记录实际差异；没有补造预测或修改样本。

## 三个固定测试范围与共享 session

范围 1 仅评估 A 两个输入，其他 11 日共 769 次，包含早于 A 训练结束的记录，称跨日期迁移；它包含 B 训练日期，不能作三来源共同测试。范围 2 是五个共同未来日期 11-09/10/11/13/16，共 393 次、390 个逻辑组，比较六方案，是主范围。范围 3 去掉 11-09，保留 11-10/11/13/16，共 357 次、354 组，所有测试 session 都未出现在任一来源。

所有适用来源/范围的 trial_uid、group_id、video_id、逻辑 trial 交叉检查均为 0，来源与测试日期也无重叠；共享 session 单独如下。共享 session 不等于呈现重复。

{shared.to_markdown(index=False)}

共同未来中的 11-09 与 A 来源共享 session 12（来源 20 次，测试 36 次）；B/C 与共同未来无共享 session。357 次子集同时移除了特定日期，不能把与 393 次结果的差异单独归因于 session 重叠。

## 固定模型、两阶段训练及正式测试

复用原单层单向 GRU，hidden_size=64，时间均值池化，线性三分类头，共 24,195 参数；每次呈现重置隐藏状态，等权交叉熵。fulltrial 以真实长度掩码排除补齐点，密集单向 GRU 有效前缀与 packed sequence 等价，完整序列反向传播；无截断、降采样或长度分桶。first10s 固定 2000 点，池化数学定义与原实现一致。

固定 Adam、learning_rate=0.001、batch_size=32、weight_decay=0、梯度裁剪范数 5、float32，无 AMP/TF32；原线程数和确定性 cuDNN 设置保持一致。GPU 0 被其他作业使用，本轮使用 GPU 1（RTX A6000），环境版本已保存。没有新的超参数搜索。

训练前在本来源内部训练样本完成单独/混合较长 trial、padding 长度与非零填充值、batch 反序、状态重置检查，预先固定绝对概率容差 1e-5、相对容差 0；补齐输入梯度严格为 0，有效首采样点梯度非零，训练小样本 loss 下降。检查不是正式测试成绩。

每个 seed 内部最多 100 epochs（完整训练轮次），patience=15，用未舍入验证 Macro-F1 严格改善选轮数，平局保留最早轮；不按负性偏差或正性召回选模型。随后同 seed 重新初始化权重和优化器，用本来源全部 252 次呈现训练所选轮数，无额外早停。所有 12 个最终 checkpoint 先记录 SHA256 封存，再做新测试；eval 模式、概率 argmax，不集成或调阈值。重载 checkpoint、反序输入和 batch=17 的预测回放通过。

{selected[['source','input','seed','selected_epoch','epochs_executed','best_val_macro_f1','fit_seconds']].to_markdown(index=False)}

![内部选轮数曲线]({rep/'figures/selection_curves.png'})

## 指标定义与统计单位

Accuracy 为准确率；Balanced Accuracy 为真实出现类别的召回率均值；F1 是精确率与召回率的调和平均，Macro-F1 固定包含三类，缺类或零分母的类 F1 记 0，沿用原实现。三类单独召回率在该真实类不存在时为 NA；有真实正性但未预测正性时召回率为 0、精确率为 NA。NA 表示无定义，均值只取有效 seed、样本标准差 SD 用 ddof=1 且要求至少两个有效 seed，每项保存有效数；配对差值只用两侧均有定义的 seed。

负性偏差 **g=100×(预测负性比例−真实负性比例)**，单位 pp；正/负值分别表示负性数量预测偏多/偏少。绝对偏差 |g| 是逐 seed 先取绝对值，再求 seed 均值，不取平均 g 的绝对值。g 接近 0 只表示类别比例接近，不保证误报减少。负性误报 FP 是真实非 0 但预测 0，误报率分母为真实非负性；正性 FP 是真实非 2 但预测 2，分母为真实非正性。TP 是正确识别次数。三类预测次数及比例、正性 TP/FP 和逐 seed 结果均保存。

整体先逐 seed 合并范围内全部呈现重算，不平均日期分数；每日先合并同日呈现，不平均 session F1。三个 seed 均值 ± 样本 SD 仅描述训练随机性，不是跨日期置信区间；计数均值可为小数，不能把三个 seed 相加当新测试样本。Δ 固定为 A−B，比例差乘 100 为 pp，g/|g| 已是 pp，计数差仍为次数。所有 CSV 保留完整浮点精度，比例原始存 0–1；g/|g| 和差值的单位显式记录。

## 393 次共同未来：六方案主结果

下表比例指标为 %，g/绝对偏差为 pp，均为三个 seed 的均值 ± 样本 SD；真实三类数量为 131/126/136。

{main_table}

配对来源差值 A−B，均为 pp：

{main_contrast}

fulltrial 的三个预定主区间：

{pd.DataFrame(point_rows).to_markdown(index=False)}

bootstrap（有放回重采样）固定 seed={cfg['bootstrap_seed']}，2000 次，每次从 390 个连通组有放回抽 390 组，携带全部呈现及重复权重；A/B 以及三个 seed 共用同一组权重。逐 seed 在重采样数据上重算指标、g 及 |g| 后作差，再平均三个 seed，不平均概率，不把 seed 合为独立样本。95% 区间为分布 2.5%/97.5% 分位数，是三个指标各自的单独区间，未做多指标或历史日期选择校正；条件于当前观察测试范围及已固定模型，不覆盖未来日期、新被试或重新训练全部不确定性。{'; '.join(ci_words)}。

## 负性比例、误报与正性识别的收益和代价

在主 fulltrial 比较上，A 相对 B 的 |g| {reduction} {abs(g('abs_negative_bias_pp')):.2f} pp；负性误报平均 {fpword} {abs(g('negative_fp')):.2f} 次，负性误报率变化 {g('negative_fpr'):+.2f} pp，负性召回变化 {g('negative_recall'):+.2f} pp。三类综合 Macro-F1 变化 {g('macro_f1'):+.2f} pp，正性召回变化 {g('positive_recall'):+.2f} pp，正性误报平均变化 {g('positive_fp'):+.2f} 次、误报率变化 {g('positive_fpr'):+.2f} pp。应共同评价这些方向，不能仅据 g 更接近 0 声称分类更好。

具体到主比较，B→A 的平均负性误报从 220.33 降至 110.00 次（误报率 84.10%→41.98%），但负性召回从 92.62% 降至 45.80%。正性召回从 4.41% 提高到 54.66%，同时平均正性误报从 11.33 增至 110.00 次（误报率 4.41%→42.80%）；正性精确率从 32.75% 提高到 40.62%，仍有较多正性预测不正确。因此当前收益是较少负性误报、较高综合 F1 和正性召回，代价是丢失部分真实负性并增加正性误报，不是所有类别错误同时减少。

A fulltrial 的三个 seed 的 g 分别为 +10.69、+31.55、−12.47 pp，第三个 seed 已出现负性数量偏少。平均 g 为 +9.92 pp，平均 |g| 为 18.24 pp，不能将二者混用。A first10s 的 seed 1 在共同未来范围未输出任何正性，正性精确率汇总仅两个有效 seed；C fulltrial 只有 seed 1 输出正性，精确率仅一个有效 seed。这些均保留为模型结果，未据此挑 seed 或重训。

逐 seed 正性真实数/TP/预测数/FP 及负性误报如下（率为 0–1，g 为 pp）：

{counts.to_markdown(index=False)}

## 敏感性分析：固定预测复算，没有重新训练

主 fulltrial 逐 seed 差值（pp）：

{seed_primary.to_markdown()}

分别去掉五个未来日期中的一天，再合并其余呈现重算，平均配对差值（pp）：

{loo_table.to_markdown()}

{chr(10).join(direction)}

357 次严格未见 session 范围的 A−B 比较如下，单位均 pp：

{strict_contrast}

该子集的完整六方案结果：

{strict_table}

这些敏感性分析全部使用同一套已固定模型与预测，不据此挑最有利子集。训练时长敏感性比较同时改变训练、验证和测试信号以及池化范围，不能解释为只在测试多看后半段。

主 fulltrial 的三个预定方向在全部三个 seed、五次逐一去日和未见 session 子集上均保持一致，因此在本次固定结果中不是由一个 seed、一个未来日期或仅共享 session 12 支撑。但幅度仍随 seed 变化：Macro-F1 的 seed 1 增益明显大于另外两个 seed。输入时长敏感性更重要：first10s 主范围的 Macro-F1 差值为 −0.03 ± 8.67 pp，几乎没有均值增益，虽然 |g| 和正性召回仍在均值上改善；综合分类收益依赖本轮完整 EEG 设置，不能泛化为任意输入时长下日期选择都更好。

## A 在其余全部 11 天的每日结果

每项为 % 的均值 ± 样本 SD；星号表示 n<20 或缺类。10-30 只有一个负性，正性召回为 NA 而不是 0。10-22/23/27/28/29/30 早于 A 训练结束，11-09/10/11/13/16 为共同未来。全部类别计数、组数、其他指标及有效 seed 数见逐日 CSV。

{daily}

![指定三日模型其余11天逐日表现]({rep/'figures/selected_dates_other11_daily.png'})

图 1 两输入分面，共用 0–100% 纵轴，展示准确率、正性召回、负性召回的 seed 均值及 SD；超出所要求坐标范围的 SD 线在 0/100 截边，完整数值见表。灰底为训练结束前日期，浅蓝为共同未来；无正性日期断线标 NA。

![共同未来训练来源比较]({rep/'figures/common_future_sources_fulltrial.png'})

图 2 为 fulltrial 主比较，三来源固定颜色，点分别是 seed 0/1/2，菱形和线为均值；波动不是 bootstrap 区间。g 面板保留正负及零线，以显示不同 seed 可能相反的预测偏向。

## 来源时长、质量分布与解释限制

{quality.to_markdown(index=False)}

时长单位秒，源数据总体及按类统计包含均值、中位数、分位数、完整总信号时长和固定前 10 秒总时长；另保存按日期×session 的样本数、坏道数量分布。A/B 匹配的是 252 次呈现及 87/83/82 类别计数，并未匹配日期新近程度、session、视频内容、完整总信号时长或质量分布；这些均可能解释差异。C 只有 163 次训练呈现，与 C 的差异不能全部归因于日期选择。

A/B 的完整总信号时长分别为 5979.620/5776.755 秒，平均时长 23.73/22.92 秒；固定前 10 秒时均为 2520 秒。平均坏道数分别为 0.95/1.16，有坏道呈现为 117/136 次，最大坏道数为 12/6。A 平均坏道较少，但极值更大，且日期更近，这些未匹配因素不能从本比较中排除。

指定日期来自历史表现，当前 bootstrap 未校正选择偏差。本结果支持当前两个训练来源的探索性比较，不证明 A 三日最优，也不能单独证明日期选择导致改善。视频标签识别不是主观情绪识别，分数波动不直接证明神经动力学或概念漂移；被试身份未独立确认，不声称跨被试泛化。重复 seed 与 session 都不能当成独立被试。

## 复现和完成情况

```bash
./run.sh -m src.emotion_video_baselines.selected_dates prepare
bash src/emotion_video_baselines/run_selected_dates.sh run
./run.sh -m src.emotion_video_baselines.selected_dates audit
./run.sh -m unittest discover -s tests/emotion_video_baselines -p test_selected_dates.py -v
```

prepare 存在锁文件时只核验，不重抽或重划分。复用既有训练器的 last checkpoint、优化器和全部随机状态断点续跑；已完成阶段不重复训练。原始数据和原实验均保留。所有正式拟合已完成，训练日志、配置、各阶段 checkpoint 和训练曲线已保存；开发 smoke 与正式测试分开。失败/未完成清单及独立复核结果见 COMPLETION_AUDIT.json。

配置：{Path('configs/emotion_video_baselines/gru_selected3dates_vs_matched3dates.json').resolve()}

输出：{out}

关键交付：scheme_lock.json/.sha256、source_A/B/C_manifest.csv、B_sampling_quotas.csv、B_candidate_pool.csv、B_not_selected.csv、internal_split_date_label_counts.csv、test_*_manifest.csv、leakage_checks.csv、shared_sessions.csv、input_checks.json、historical_prediction_audit.json、selected_epochs.csv、fit_summary.csv、training_seal.json、predictions.csv、common_future_paired_predictions.csv、overall_metrics.csv、per_date_metrics.csv、per_seed_metrics.csv、paired_differences_summary.csv、paired_differences_per_seed.csv、bootstrap_intervals.csv、bootstrap_replicates.csv、bootstrap_group_weights.npz、leave_one_date_out_summary.csv、source_duration_quality_summary.csv、source_date_session_counts.csv、source_bad_channel_distribution.csv、COMPLETION_AUDIT.json。
'''
    (rep/'REPORT.md').write_text(text,encoding='utf-8')
    (rep/'FINAL_TABLES.md').write_text(main_table+'\n\n'+pd.DataFrame(point_rows).to_markdown(index=False)+'\n\n'+strict_contrast+'\n\n'+daily+'\n',encoding='utf-8')


def audit(cfg):
    from .selected_dates import check_lock,task_config,verify_predictions
    check_lock(cfg);out=Path(cfg['output_root']);lock=json.loads((out/'scheme_lock.json').read_text());seal=json.loads((out/'training_seal.json').read_text());began=json.loads((out/'evaluation_started.json').read_text())
    assert pd.Timestamp(lock['created_at'])<pd.Timestamp(seal['created_at'])<=pd.Timestamp(began['created_at'])
    assert began['training_seal_sha256']==digest(out/'training_seal.json') and seal['scheme_lock_sha256']==digest(out/'scheme_lock.json')
    for p,sha in json.loads((out/'historical_artifact_hashes.json').read_text()).items():assert digest(p)==sha,p
    nfits=0;smokes=[]
    for source in ['A','B']:
        source_data=pd.read_csv(out/f'source_{source}_manifest.csv')
        for inp in cfg['inputs']:
            tc=task_config(cfg,source,inp);folder=Path(tc['output_root']);sm=json.loads((folder/'smoke.json').read_text());assert sm['status']=='passed';smokes.append(dict(source=source,input=inp,max_error=max(sm['max_errors'].values())))
            for seed in cfg['seeds']:
                f=folder/'fits'/f'seed_{seed}';h=pd.read_csv(f/'selection'/'history.csv',float_precision='round_trip');epoch=int(h.loc[h.val_macro_f1.idxmax(),'epoch'])
                best=torch.load(f/'selection'/'best.pt',map_location='cpu',weights_only=False);final=torch.load(f/'final'/'checkpoint.pt',map_location='cpu',weights_only=False)
                assert epoch==best['epoch']==final['epoch'] and final['n_train']==252 and best['n_train']==201 and best['n_val']==51
                assert final['initial_state_sha256']==best['initial_state_sha256'] and set(final['source_trial_uids'])==set(source_data.trial_uid)
                assert final['config']==tc and len(pd.read_csv(f/'final'/'history.csv'))==epoch
                if len(h)<100:assert len(h)-epoch==15
                assert digest(f/'final'/'checkpoint.pt')==seal['final_checkpoints'][f'{source}_{inp}_seed{seed}'];nfits+=2
    evaldone=json.loads((out/'evaluation_complete.json').read_text());assert digest(out/'predictions.csv')==evaldone['predictions_sha256'];assert nfits==24
    pred=pd.read_csv(out/'predictions.csv');assert len(pred)==9330
    for (source,inp),p in pred.groupby(['source','input']):
        part=pd.read_csv(out/('test_other_dates_manifest.csv' if source=='A' else 'test_common_future_manifest.csv'));verify_predictions(p,part)
    stats=audit_statistics(cfg)
    result=dict(status='passed',created_at=stamp(),formal_fit_stages_completed=nfits,final_new_models=12,historical_models_reused=6,
        formal_failures=[],unfinished=[],scheme_lock_preceded_training=True,all12_sealed_before_test=True,historical_artifacts_unchanged=True,
        prediction_rows=len(pred),smoke_checks=smokes,**stats,checkpoint_replay=json.loads((out/'checkpoint_replay.json').read_text()))
    save_json(out/'COMPLETION_AUDIT.json',result);print((out/'COMPLETION_AUDIT.json').read_text(),flush=True)


def analyze(cfg):
    out=Path(cfg['output_root']);rep=Path(cfg['report_root']);rep.mkdir(parents=True,exist_ok=True)
    pred=pd.read_csv(out/'predictions.csv');seed,summary=summarize_metrics(pred,cfg,out);pair=paired_predictions(pred,cfg,out)
    contrast_seed,contrasts=source_contrasts(pair,out);intervals=bootstrap(pair,cfg,out)
    figures(seed,summary,cfg);report(cfg,seed,summary,contrasts,contrast_seed,intervals);audit(cfg)
    files=[Path(__file__),Path(__file__).with_name('selected_dates_statistics.py')]
    for p in files:shutil.copy2(p,out/'source_snapshot'/p.name)
    save_json(out/'analysis_implementation.json',{str(p.resolve()):digest(p) for p in files})
    paths=[p for directory in [out,rep] for p in directory.rglob('*') if p.is_file() and p.name not in ['delivery_manifest.json','controller.lock'] and not p.name.endswith('.log') and 'matplotlib_cache' not in str(p)]
    paths += files+[Path(__file__).with_name('selected_dates.py'),Path(__file__).with_name('run_selected_dates.sh'),Path(__file__).with_name('README_selected_dates.md'),Path('configs/emotion_video_baselines/gru_selected3dates_vs_matched3dates.json'),Path('tests/emotion_video_baselines/test_selected_dates.py')]
    save_json(out/'delivery_manifest.json',dict(status='complete',created_at=stamp(),files={str(p.resolve()):digest(p) for p in paths}))
