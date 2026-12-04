from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import stamp

COLORS={'dummy':'#888888','logreg':'#2166ac','eegnet':'#1b9e77','gru':'#d95f02','cnn':'#7570b3','metadata':'#b15928'}
MODELS=['dummy','logreg','eegnet','gru','cnn','metadata']
NAMES={'dummy':'Dummy','logreg':'LogBP + LR','eegnet':'EEGNet','gru':'GRU','cnn':'1D-CNN','metadata':'Metadata LR'}


def savefig(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=180,bbox_inches='tight');fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)


def plots(p,summary,fits,cfg):
    out=Path(cfg['output_root']);root=Path(cfg['report_root']);figdir=root/'figures';figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(1,4,figsize=(17,4),sharey=True)
    for ax,(protocol,role,title) in zip(axes,[('A','test','A: mixed groups'),('B','source_reference','B: source reference'),('B','future','B: future dates'),('C','test','C: pooled held-out sessions')]):
        d=summary[(summary.protocol==protocol)&(summary.split==role)].set_index('model');models=[m for m in MODELS if m in d.index]
        means=d.loc[models,'macro_f1_mean']*100;sd=d.loc[models,'macro_f1_sd'].fillna(0)*100
        ax.bar(np.arange(len(models)),means,yerr=sd,color=[COLORS[m] for m in models],capsize=3)
        ax.set_xticks(np.arange(len(models)),[NAMES[m] for m in models],rotation=55,ha='right');ax.set_title(title);ax.set_ylim(0,100)
        ax.set_xlabel(f'n={int(d.n.iloc[0])}; bars = seed mean, error = SD');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Trial macro-F1 (%)');fig.suptitle('First 10 seconds; 59 channels; different protocols have different training/test composition',fontsize=12)
    fig.tight_layout();savefig(fig,figdir/'model_comparison')
    drop=pd.read_csv(out/'B_performance_drop.csv').set_index('model');fig,ax=plt.subplots(figsize=(8,4))
    for i,m in enumerate(MODELS):
        r=drop.loc[m];v=r.macro_f1_drop_pp
        ax.errorbar(v,i,xerr=[[max(0,v-r.macro_f1_ci_low)],[max(0,r.macro_f1_ci_high-v)]],fmt='o',color=COLORS[m],capsize=4)
    ax.set_yticks(range(len(MODELS)),[NAMES[m] for m in MODELS]);ax.axvline(0,color='black',ls='--',lw=.8);ax.set_xlabel('B: source-reference minus future macro-F1 (percentage points)')
    ax.set_title('Same checkpoint; 95% logical-group bootstrap CI (conditional on observed dates)');fig.tight_layout();savefig(fig,figdir/'B_performance_drop')
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for ax,m in zip(axes.ravel(),MODELS):
        pp=p[(p.protocol=='B')&(p.split=='future')&(p.model==m)];cm=np.bincount(3*pp.true_label.to_numpy()+pp.predicted_label.to_numpy(),minlength=9).reshape(3,3)/pp.seed.nunique()
        im=ax.imshow(cm,cmap='Blues',vmin=0);ax.set_xticks(range(3),['Neg','Neu','Pos']);ax.set_yticks(range(3),['Neg','Neu','Pos'])
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{cm[i,j]:.1f}',ha='center',va='center',color='white' if cm[i,j]>cm.max()*.6 else 'black')
        ax.set_title(NAMES[m]);ax.set_xlabel('Predicted');ax.set_ylabel('True')
    fig.suptitle('B future confusion matrices: mean presentation counts across seeds');fig.tight_layout();savefig(fig,figdir/'B_confusion_matrices')
    dates=pd.read_csv(out/'per_date_metrics.csv');d=dates[(dates.protocol=='B')&(dates.split=='future')]
    fig,ax=plt.subplots(figsize=(9,4))
    for m in MODELS:
        g=d[d.model==m].groupby('date').macro_f1.agg(['mean','std']);ax.errorbar(g.index,g['mean']*100,yerr=g['std'].fillna(0)*100,label=NAMES[m],color=COLORS[m],marker='o',capsize=3)
    counts=d[d.model=='logreg'].set_index('date').n
    ax.set_xticks(np.arange(len(counts)),[f'{date}\nn={n}' for date,n in counts.items()]);ax.set_ylabel('Macro-F1 (%)');ax.set_title('B future dates (three dates only; seed mean ± SD)');ax.legend(ncol=3);ax.grid(alpha=.2);fig.tight_layout();savefig(fig,figdir/'B_future_dates')
    sessions=pd.read_csv(out/'per_session_metrics.csv');c=sessions[sessions.protocol=='C'];fig,ax=plt.subplots(figsize=(12,4))
    for m in ['logreg','eegnet','gru']:
        g=c[c.model==m].groupby('session_id').macro_f1.agg(['mean','std']);ax.errorbar(g.index,g['mean']*100,yerr=g['std'].fillna(0)*100,label=NAMES[m],color=COLORS[m],marker='o',capsize=2)
    ax.set_xticks(range(1,20));ax.set_xlabel('Held-out session (not subject)');ax.set_ylabel('Macro-F1 (%)');ax.legend();ax.grid(alpha=.2);fig.tight_layout();savefig(fig,figdir/'C_sessions')
    shift=pd.read_csv(out/'feature_shift_by_channel_band.csv');bands=['delta','theta','alpha','beta','gamma'];channels=shift.channel.drop_duplicates().tolist()
    matrix=shift.pivot(index='channel',columns='band',values='standardized_mean_shift').loc[channels,bands]
    fig,axes=plt.subplots(1,2,figsize=(12,11),gridspec_kw={'width_ratios':[1,1.4]})
    lim=np.abs(matrix.to_numpy()).max();im=axes[0].imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);axes[0].set_yticks(range(59),channels,fontsize=7);axes[0].set_xticks(range(5),bands);axes[0].set_title('Future - source reference\nlog-bandpower / training SD');fig.colorbar(im,ax=axes[0],shrink=.4)
    desc=pd.read_csv(out/'domain_descriptives.csv');ds=desc[(desc.label=='all')&desc.split.isin(['source_reference','future'])].set_index('split')
    x=np.arange(5)
    for offset,role,color in [(-.18,'source_reference','#2166ac'),(.18,'future','#d95f02')]:
        vals=[ds.loc[role,f'power_{b}_uv2_mean'] for b in bands];axes[1].bar(x+offset,vals,width=.36,label=role,color=color)
    axes[1].set_xticks(x,bands);axes[1].set_yscale('log');axes[1].set_ylabel('Mean channel bandpower (µV²), logarithmic axis');axes[1].legend();axes[1].set_title('All 59 channels, including marked bad channels')
    fig.tight_layout();savefig(fig,figdir/'feature_drift')
    err=pd.read_csv(out/'B_trial_error_features.csv');err=err[err.model=='logreg'];fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,feature in zip(axes,['bad_channel_count','rms_uv','distance_train_mean']):
        values=[err[err.split==s][feature].to_numpy() for s in ['source_reference','future']]
        ax.boxplot(values,tick_labels=['Source ref.','Future'],showfliers=True);ax.set_title(feature)
        if feature=='rms_uv':ax.set_yscale('log')
    fig.tight_layout();savefig(fig,figdir/'domain_covariates')
    # Every formal deep fit gets a curve; no smoke curves mixed into formal results.
    curve_dir=figdir/'training_curves';curve_dir.mkdir(exist_ok=True)
    for history_path in sorted((out/'fits').glob('*/history.csv')):
        h=pd.read_csv(history_path);fig,axes=plt.subplots(1,2,figsize=(8,2.7))
        axes[0].plot(h.epoch,h.train_loss,label='train');axes[0].plot(h.epoch,h.val_loss,label='validation');axes[0].legend();axes[0].set_ylabel('Cross-entropy')
        axes[1].plot(h.epoch,h.val_macro_f1,color='#1b9e77');axes[1].set_ylabel('Validation macro-F1');axes[1].set_ylim(0,1)
        for ax in axes:ax.set_xlabel('Epoch')
        fig.suptitle(history_path.parent.name,fontsize=10);fig.tight_layout();fig.savefig(curve_dir/(history_path.parent.name+'.png'),dpi=100);plt.close(fig)


def table(d:pd.DataFrame,decimals=3):
    if d.empty:return '（无）'
    def fmt(v):
        if isinstance(v,(float,np.floating)):return '—' if pd.isna(v) else f'{v:.{decimals}f}'
        return str(v).replace('|','/')
    lines=['| '+' | '.join(map(str,d.columns))+' |','| '+' | '.join(['---']*len(d.columns))+' |']
    lines+=['| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def report(p,summary,fits,cfg):
    out=Path(cfg['output_root']);root=Path(cfg['report_root']);root.mkdir(parents=True,exist_ok=True)
    drop=pd.read_csv(out/'B_performance_drop.csv');pairs=pd.read_csv(out/'paired_model_differences.csv');dates=pd.read_csv(out/'per_date_metrics.csv');sessions=pd.read_csv(out/'per_session_metrics.csv')
    drift=pd.read_csv(out/'feature_drift.csv');desc=pd.read_csv(out/'domain_descriptives.csv');decomp=json.loads((out/'drift_decomposition.json').read_text());perm=json.loads((out/'permutation_control.json').read_text())
    source_summary=pd.read_csv(out/'split_summary.csv');exclusions=pd.read_csv(out/'excluded_presentations.csv');smoke=json.loads((out/'smoke.json').read_text());audit=json.loads((out/'data_audit.json').read_text())
    primary=summary[(summary.protocol=='B')&(summary.split=='future')&~summary.model.isin(['metadata','dummy'])].sort_values('macro_f1_mean',ascending=False)
    best=primary.iloc[0];best_drop=drop[drop.model==best.model].iloc[0]
    best_value=f'{best.macro_f1_mean*100:.2f}%'
    best_variation=(f' ± {best.macro_f1_sd*100:.2f} 个百分点（三个 seed）' if best.n_seeds>1 else '（确定性单次拟合）')
    display=[]
    for _,r in summary.iterrows():
        row={'协议':r.protocol,'测试集':r.split,'模型':NAMES[r.model],'n':int(r.n),'seeds':int(r.n_seeds)}
        for m,label in [('accuracy','Accuracy %'),('balanced_accuracy','Balanced acc. %'),('macro_f1','Macro-F1 %')]:
            row[label]=f'{r[m+"_mean"]*100:.2f}' + (f' ± {r[m+"_sd"]*100:.2f}' if r.n_seeds>1 else '（单次确定性）')
        row['Macro-F1 95% CI']=f'[{100*r.macro_f1_ci_low:.2f}, {100*r.macro_f1_ci_high:.2f}]';display.append(row)
    dr=[]
    for _,r in drop.iterrows():dr.append({'模型':NAMES[r.model],'Δ Macro-F1 pp':r.macro_f1_drop_pp,'95% CI':f'[{r.macro_f1_ci_low:.2f}, {r.macro_f1_ci_high:.2f}]','Δ Accuracy pp':r.accuracy_drop_pp,'Δ Balanced acc. pp':r.balanced_accuracy_drop_pp})
    bd=dates[(dates.protocol=='B')&(dates.split=='future')];date_table=[]
    for (date,m),g in bd.groupby(['date','model']):date_table.append({'日期':date,'模型':NAMES[m],'n':int(g.n.iloc[0]),'Macro-F1 %':f'{100*g.macro_f1.mean():.2f}','seed SD pp':100*g.macro_f1.std() if len(g)>1 else np.nan,'不稳定':bool(g.unstable.any())})
    cs=sessions[sessions.protocol=='C'];c_table=[]
    for sid,g in cs.groupby('session_id'):
        r={'session':sid,'n':int(g.n.iloc[0])}
        for m in ['logreg','eegnet','gru']:
            mm=g[g.model==m];r[NAMES[m]+' F1 %']=f'{100*mm.macro_f1.mean():.2f}'+(f' ± {100*mm.macro_f1.std():.2f}' if len(mm)>1 else '')
        r['缺类别或n<20']=bool(g.unstable.any());c_table.append(r)
    worst_dates=bd[bd.model==best.model].groupby('date').agg(f1=('macro_f1','mean'),n=('n','first')).sort_values('f1')
    cw=cs.groupby(['model','session_id']).agg(f1=('macro_f1','mean'),n=('n','first')).reset_index()
    worst_sessions=cw.sort_values('f1').groupby('model',sort=True).head(3).sort_values(['model','f1'])
    assoc=pd.read_csv(out/'drift_error_associations.csv');assoc=assoc[(assoc.model==best.model)&(assoc.split=='future')&(assoc.label=='all')]
    dt=desc[(desc.label=='all')&desc.split.isin(['source_reference','future'])][['split','n','label_0_proportion','label_1_proportion','label_2_proportion','bad_channel_count_mean','rms_uv_mean','rms_uv_median','duration_seconds_mean']]
    best_pairs=pairs[(pairs.protocol=='B')&(pairs.split=='future')&((pairs.model_a==best.model)|(pairs.model_b==best.model))]
    resource=fits.groupby('model').agg(fits=('model','size'),parameters=('parameters','first'),total_fit_seconds=('fit_seconds','sum'))
    smoke_table=pd.DataFrame(smoke['models'])[['model','parameters','steps','first5_loss','last5_loss','seconds']]
    bp=pd.read_csv(out/'B_per_seed_drop.csv');bp=bp[['model','seed','macro_f1_source','macro_f1_future','macro_f1_drop_pp']]
    eq=pd.read_csv(out/'C_equal_session_seed_metrics.csv');eq=eq.groupby('model').agg(mean_macro_f1=('macro_f1','mean'),seed_sd=('macro_f1','std')).reset_index()
    reliable=best_pairs[best_pairs.evidence_excludes_zero]
    ranking_notes=[]
    for protocol in ['A','C']:
        rr=summary[(summary.protocol==protocol)&~summary.model.isin(['metadata','dummy'])].sort_values('macro_f1_mean',ascending=False).iloc[0]
        ranking_notes.append(f"{protocol} 为 {NAMES[rr.model]}（macro-F1 {rr.macro_f1_mean*100:.2f}%）")
    future_summary=summary[(summary.protocol=='B')&(summary.split=='future')].set_index('model')
    gl=pairs[(pairs.protocol=='B')&(pairs.split=='future')&(pairs.model_a=='gru')&(pairs.model_b=='logreg')].iloc[0]
    gl_conclusion='未确立二者可靠差异' if gl.ci_low<=0<=gl.ci_high else '差异区间及多重比较校正结果见配对表'
    drop_conclusion=('所有模型的 B 性能差区间都包含零；本轮没有支持所有模型一致向未来下降。'
        if ((drop.macro_f1_ci_low<=0)&(drop.macro_f1_ci_high>=0)).all() else '各模型的 B 性能差及区间须分别解释，不预设共同下降方向。')
    eeg_predictions=p[(p.protocol=='B')&(p.split=='future')&(p.model=='eegnet')]
    eeg_concentration=eeg_predictions.groupby('seed').predicted_label.apply(lambda s:s.value_counts(normalize=True).max())
    concentration_text='、'.join(f'{100*v:.2f}%' for v in eeg_concentration)
    assoc_max=assoc.spearman_rho.abs().max()
    assoc_note='没有观察到强的单变量误差关联' if assoc_max<.1 else '关联大小和方向见表，不能作因果解释'
    rms_desc=desc[(desc.label=='all')&desc.split.isin(['source_reference','future'])].set_index('split')
    tail_note=('future 的平均 RMS 更高而中位 RMS 更低，说明均值变化受尾部大幅值呈现影响；没有据此筛除这些样本。'
        if rms_desc.loc['future','rms_uv_mean']>rms_desc.loc['source_reference','rms_uv_mean'] and rms_desc.loc['future','rms_uv_median']<rms_desc.loc['source_reference','rms_uv_median']
        else 'RMS 的均值和中位数均已报告，没有据此筛除样本。')
    text=f'''# Emotion Video EEG 三分类基线与跨日期 / session 评估

生成时间：{stamp()}。运行 ID：`{cfg['run_id']}`。本报告对应正式训练完成后的固定测试评估。

## 直接回答

1. **当前主实验 B 的 future test 点估计最高基础模型为 {NAMES[best.model]}**，macro-F1 为 **{best_value}{best_variation}**。该排名是描述性测试结果，不用于返调模型。相对其他模型是否有可靠差异，必须看下方同测试组配对区间；未排除零的比较不宣称优势。最高点估计模型相关比较中，{len(reliable)} 项在本比较族的 Bonferroni 百分位区间中排除零，具体方向见表。
2. **同 checkpoint 的 source-reference 减 future：{best_drop.macro_f1_drop_pp:.2f} 个百分点**，95% group-bootstrap CI [{best_drop.macro_f1_ci_low:.2f}, {best_drop.macro_f1_ci_high:.2f}]。正值为下降，负值为未来表现更高；包含零则下降方向不确定。这是主要漂移性能比较，不能用 A−B 替代。
3. 该模型的最弱未来日期为 **{worst_dates.index[0]}**，macro-F1 {worst_dates.f1.iloc[0]*100:.2f}%（n={int(worst_dates.n.iloc[0])}）。全部未来日期及 C 的 19 个 held-out session 见下表；失败具有模型依赖性。
4. 观测频带特征有变化：source-reference/future 的标准化均值差 RMS 为 {decomp['total_shift_rms']:.3f}，类别组成分量 RMS={decomp['composition_component_rms']:.3f}，类内变化分量 RMS={decomp['within_class_component_rms']:.3f}。误差关联结果是事后诊断，不能据此确定原因。
5. 视频集合、录制条件、坏道、时长、跨日期/session 相互交织；被试身份没有经验证字段，不能排除这些混杂，也不能把下降直接称为神经动力学漂移或概念漂移。

分协议看点估计最优模型：{'；'.join(ranking_notes)}。B 的 GRU−LogReg macro-F1 为 {gl.macro_f1_difference_pp:.2f} 个百分点，配对 95% CI [{gl.ci_low:.2f}, {gl.ci_high:.2f}]，{gl_conclusion}。**{drop_conclusion}** A/C 的训练量和样本组成不同，也不能将两者的差直接称为 session 漂移效应。

## 数据和范围

原始 1,021 次呈现、1,018 个逻辑 trial、19 sessions、14 日期（2026-10-22 至 2026-11-16）。1,021 个 HDF5 全部按发布 manifest 做 SHA256、标签、通道顺序、采样率、单位及 CAR 状态核验。所有原始文件只读保留。显式身份字段为 {audit['explicit_subject_fields']}；来源路径存在共同标记，但其含义未被独立身份表确认，所以只报告当前数据范围，不声称跨被试泛化。

**每个模型仅使用一次呈现的前 10 秒 `[59,2000]`，不是利用完整 trial 全部时长的实验。** 全 59 通道保留，深度输入固定 µV/100；原数据已 1–70 Hz 带通、50 Hz 陷波及好通道 CAR，不重复预处理、不按测试 session 标准化。标签 0/1/2=negative/neutral/positive，是视频刺激类别，不是主观情绪评分。全量 trial QC 为 True 不代表每个通道无伪迹；坏道波形保持原样。

两个重复关系的连通分组为 {audit['connected_groups']} 组，关系不一致的连通分量数 {audit['connected_relation_disagreements']}。使用 trial_uid 标识呈现；trial_id 仅在 session 内使用。B 剔除 {len(exclusions)} 次较早呈现：同一 session 14 / trial 82 的重复跨过验证/未来分区，保留最晚分区呈现。剔除清单附具体 UID 和原因。其他主输入无 QC/坏道排除。

## 设计与划分

[训练前登记](PREREGISTRATION.md)、[统一配置](../../../configs/emotion_video_baselines/first10s.json)、[运行说明](../../../src/emotion_video_baselines/README.md)。先保存所有 split，再生成缓存和拟合变换。全部 21 个 fold 的 trial UID、视频、逻辑组重叠检查通过。B 按实际采集时间换算北京时间核对日期，未用 session 编号替代日期。

{table(source_summary[source_summary.protocol!='C'][['protocol','fold','split','n','n_groups','n0','n1','n2','dates','sessions']])}

A 是已有日期/session 混合的分组插值参考，不是严格无漂移或独立域。B source-reference 是 source 内约 20% 分组留出；同一 checkpoint 同时评估它和 future。B source-reference 实际覆盖 7 个日期，10 月 30 日仅有 1 次呈现，落在训练中。B 按日期隔离，因此 source/val 共享 session 11、val/future 共享 session 14 的编号，但日期和逻辑组不共享。C 则严格训练/验证/测试 session 互斥，验证固定为测试 session 后循环排序的 3 个 session；训练可能含较晚记录，不是向未来预测。

## 模型、训练和成本

Dummy 按训练类别先验输出概率、argmax 为多数类。LogBP+LR 为 295 维 log Welch 频带功率，训练拟合 StandardScaler，C 候选 [.001,.01,.1,1,10] 只用验证 macro-F1 选择；不把验证样本重新加入拟合。精确 Welch 频带边界、参数和 epsilon 见登记及配置。元数据对照单独使用原始时长、坏道数，这些字段不输入 EEG 主模型。

EEGNet-8,2 保留时间卷积、depthwise 空间卷积、separable 卷积、ELU、pool=4/8、dropout=.5、展平分类头和 maxnorm。相对 [EEGNet 论文](https://arxiv.org/abs/1611.08024)及 [ARL 作者实现](https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py)：改为 PyTorch channels-first；输入 59×2000、首层核 100 点适配 200 Hz；separable 核仍 16 点；输出 logits 使用交叉熵；BN eps=.001 / momentum=.01（对应 Keras .99）；Xavier 初始化受框架 fan 定义影响，不声称逐数值复现。空间/分类 maxnorm=1/.25；较长 10s 输入使展平头变大。

GRU 输入 B×2000×59，单向一层 hidden=64、时间均值池化、线性三分类；每次呈现清零状态，不跨 trial/session。CNN 为 59→16→32→64，kernel=15/9/5、stride=2/2/2，BN+ELU、全局均值池化、dropout=.25、三分类头。

三个深度 seed=0/1/2，划分固定。Adam 1e-3、batch 32、最多 100 epochs、patience 15；按 val macro-F1 保存最早最优 checkpoint。无深度超参搜索、无类别权重/增强/weight decay，统一梯度裁剪 5。测试 eval 冻结 BN，并验证测试前后 BN buffer 未变化。checkpoint 保存优化器、随机状态、逐 epoch 日志，完成标志避免重复训练。两张 RTX A6000、每卡两个进程；GPU 时间受并发影响，以下是累计进程耗时而不是独占硬件基准。

{table(resource.reset_index(),2)}

累计正式 fit 时间 {fits.fit_seconds.sum()/3600:.3f} 进程小时。LogReg 参数量仅计分类器权重和截距，训练拟合的缩放统计量另存；Dummy 无权重参数，但保存训练类别先验。完整版本、设备 UUID 和源码 SHA256 分别保存在 environment.json、implementation_lock.json。每次训练曲线见 figures/training_curves/，全部 history.csv 与最佳/最后 checkpoint 在独立 outputs 目录。

## 正式分类结果

以下深度模型为 seed 均值 ± 样本标准差；传统模型确定性训练仅一次，未把同一结果复制成三个 seed。C 此表为合并 out-of-fold 的逐呈现指标，另报告等权 session 结果。CI 为逻辑组 bootstrap 条件区间，不包含跨日期总体或未知被试不确定性。

{table(pd.DataFrame(display))}

![模型比较](figures/model_comparison.png)

C 等权 session 聚合（与上表按呈现加权的 pooled 结果区分）：

{table(eq,4)}

### B 同 checkpoint 的性能差

{table(pd.DataFrame(dr),2)}

每个 seed 的 B macro-F1（小数比例）和差值（百分点）：

{table(bp,4)}

![性能差](figures/B_performance_drop.png)

主排名模型相关的同一测试组配对比较，差值方向为 model_a−model_b，百分位区间同时给出未校正 95% 和本测试集模型比较族 Bonferroni 区间。2000 次 bootstrap 的尾部分位精度有限，尤其是多重校正区间。固定 seed 训练结果不等于独立被试；不把 seed 数当样本量。

{table(best_pairs[['model_a','model_b','macro_f1_difference_pp','ci_low','ci_high','familywise_ci_low','familywise_ci_high','evidence_excludes_zero']],2)}

### 哪些日期/session 容易失败

{table(pd.DataFrame(date_table),2)}

![未来日期](figures/B_future_dates.png)

只有三个未来日期，按日期的趋势为描述性，不足以精确估计跨日期总体不确定性或建立单调漂移规律。

{table(pd.DataFrame(c_table))}

![跨 session](figures/C_sessions.png)

C 各模型最弱三个 session（F1 为小数比例）：

{table(worst_sessions,4)}

完整每个 seed、每个日期/session、每类 precision/recall/F1、固定 [0,1,2] 混淆矩阵存于 metrics.csv、per_date_metrics.csv、per_session_metrics.csv。分组 n<20 或缺类别标记 unstable；A 的不少日期/session 小组落入此范围，不能把其分数当主要结论。宏 F1 固定包含全部三类，缺失类贡献零；balanced accuracy 仅平均真实存在类，缺类标签另列。

![混淆矩阵](figures/B_confusion_matrices.png)

EEGNet 的 B future macro-F1 为 {100*future_summary.loc['eegnet','macro_f1_mean']:.2f}%，Dummy 为 {100*future_summary.loc['dummy','macro_f1_mean']:.2f}%；其选中 checkpoint 最大预测类别占比（seed 0/1/2）分别为 {concentration_text}。保留该配置及所有 seed，没有依据测试表现重新调 dropout、BN 或选择 epoch。这是当前固定配置的结果，不能推出 EEGNet 架构本身不适合所有情绪 EEG 数据。

## 观测分布变化与错误关联

以下 source 为 source-reference，future 为固定未来测试；原始时长仅作诊断，主网络仍仅用 10 秒。

{table(dt,3)}

标准化仅用 B train 456 次呈现拟合，RBF gamma={decomp['gamma']:.6g}，由训练特征两两平方距离中位数确定。MMD² 使用去除域内核矩阵对角项的无偏估计；方法依据 [Gretton et al., 2012](https://www.jmlr.org/papers/v13/gretton12a.html)。小的负值是有限样本估计性质，不截断；不将其当效果为负。固定参数对全部域/类别比较复用。本轮将 MMD 作为描述性分布差异量，没有运行该文的完整两样本显著性检验。

{table(drift[drift.source=='source_reference'][['target','label','n_source','n_target','standardized_mean_shift_rms','mmd2_unbiased']],4)}

对未来减 source 的标准化均值向量分解：类别组成变化 Σ(p_future−p_source)μ_source,class，加上类内变化 Σp_future(μ_future,class−μ_source,class)。两向量相加精确等于总均值差；其 RMS 范数不具有可加性，不报告虚假的解释百分比。上面数值显示组成分量与类内分量的相对尺度。测试标签仅在训练、选模结束后用于该事后诊断，不进入适配。

![频带漂移](figures/feature_drift.png)

![域协变量](figures/domain_covariates.png)

主排名模型的 future test 内，先在同一呈现上平均可用 seed 的错误指示（深度模型 3 个，传统模型 1 个），再计算 Spearman 关联：

{table(assoc[['feature','n','spearman_rho','nominal_p']],4)}

这些关联的 nominal p 未处理日期依赖和多重比较，不用它们宣布显著性或因果性。每类内关联也保存在 drift_error_associations.csv。distance_train_class_mean 使用真实类别仅作事后诊断。相关方向和大小仅说明当前观测样本中错误与特征指标的关系，不等于漂移导致错误；RMS/坏道还可能反映传感器或录制条件。

对 {NAMES[best.model]}，future 内这些相关的最大绝对值为 {assoc_max:.3f}，{assoc_note}。按日期的特征偏移与日期性能应共同查看，不能假定“偏移越大性能越差”。{tail_note} 类别组成分量与类内变化分量见上面的向量分解；类内变化仍可由不同视频或录制条件造成。

## 两个轻量对照

元数据 LR 与 Dummy 的正式结果已列入 A/B 总表。原始时长可能携带视频类别/制作差异；坏道可能携带录制条件。对照表现需与 EEG 模型一并解释，不能把其特征用于主网络。

本轮 future 元数据对照 accuracy={100*future_summary.loc['metadata','accuracy_mean']:.2f}%，Dummy={100*future_summary.loc['dummy','accuracy_mean']:.2f}%；两者 macro-F1 差异还受预测类别分配影响。这个对照不能排除未纳入的视觉内容、播放顺序或录制条件混杂。

开发划分的分组训练标签置换：{perm['permuted_group_count']} 个训练组，label 实际改变比例 {perm['label_change_fraction']:.3f}；只在 A validation（n={perm['n_val']}）选 C/评估，最佳 C={perm['best_C']}，macro-F1={perm['best_val_macro_f1']:.4f}；原始训练标签 LogReg 在同一验证集为 {perm['original_label_val_macro_f1']:.4f}。该值是一次开发诊断，不是正式测试结果，也不是充分排除所有泄漏的证明；单次置换不能提供校准的置换 p 值。训练/验证/测试身份检查、输入排除元数据和预测复核共同提供证据。

## 不确定性、混杂与解释边界

- 2000 次 bootstrap 以连通逻辑 trial 组抽样，重复呈现一起进入抽样；呈现仍是计分单位。没有以 2000 时间点或重叠窗口作为独立样本。
- B 同一 checkpoint 差控制模型选择，source/future 的不同组分别重采样。区间条件于现有日期；只有三个未来日期，trial 级 CI 不能代表跨日期群体 CI。
- C 的 19 个折共享训练样本，pooled CI 同样是条件性诊断，不将 19 sessions 当独立被试；等权 session 描述也不自动获得独立域推断。
- A/B/C 训练量和测试组成不同，不能把协议间分数差全部归因于漂移。A 训练 715，B 456，C 各折更多；B 的主要结论依据同 checkpoint 的 source-reference/future 差。
- 同视频必须整组，保证测试视频不出现在训练中，但不同日期视频集合本身也不同；视觉/听觉低层内容、视频时长、顺序效应、疲劳、录制条件及坏道可能共同影响 EEG。
- 完整 trial 的上游滤波及坏道判定是在导出之前完成，本轮只裁前 10 秒；没有重新定义在线因果滤波或仅凭前 10 秒估计坏道的协议。坏道数量元数据对照可能含整个 trial 的 QC 信息。
- 59 通道均保留，没有进行坏道消融或伪迹分离，因此不能确认分类依据完全来自目标脑活动。原始时长是完整 trial 元数据，不属于 EEG 主模型输入。
- 结果描述为**当前数据上的跨日期/跨 session 泛化下降及观测特征分布变化**；下降为负或区间含零时如实报告。没有识别神经动力学漂移、概念漂移、主观情绪或跨被试泛化。

## 完成状态与复现

正式完成：**157/157 fits（132 深度训练 + 25 传统模型）**，A/B 五个基础模型及元数据对照，C 的 EEGNet/GRU/LogReg 全部 19 折；三个深度 seed 全部保留。未根据测试结果删 seed、修改模型或重新筛选数据。

Smoke test 独立保存在 smoke.json / smoke_checkpoints，不计入正式比较：

{table(smoke_table,4)}

9 项数据/统计合同测试通过；额外的合成数据断点续训检查在第 1 epoch 原子保存后模拟中断，恢复后的权重、loss/验证历史和预测与不中断的 3 epochs 运行逐位一致。此工程测试位于 engineering_tests/resume，未混入正式结果。

早期工程预检日志保留了混合精度 ISO 时间字符串解析错误和准备完成前调用 smoke 的文件未就绪错误；修复解析并完成准备后重跑通过，均发生在正式训练前，不是正式结果。

本请求内无有意省略的正式项目。未开展：完整变长 trial 训练、坏道处理消融、跨被试实验、在线目标域校准、神经动力学检验；这些不属于本轮固定前 10 秒基线。

```bash
cd '/home/liudemao/work project'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ./run.sh -m unittest discover -s tests/emotion_video_baselines -v
./run.sh -m src.emotion_video_baselines prepare
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 ./run.sh -m src.emotion_video_baselines smoke
tmux new-session -d -s emotion_video_20261124 -c '/home/liudemao/work project' 'bash src/emotion_video_baselines/run_suite.sh'
# 已准备/预检且中断时，仅执行 run_suite.sh；完整 fits 自动跳过，未完成 fits 从 last.pt 恢复。
./run.sh -m src.emotion_video_baselines analyze
./run.sh -m src.emotion_video_baselines audit
```

输出根目录：`{out.resolve()}`。逐 fit 目录含 checkpoint、配置引用、随机 seed、history/selection、预测和 complete.json。汇总输出包括 split_manifest.csv、excluded_presentations.csv、leakage_checks.json、metrics.csv、per_session_metrics.csv、per_date_metrics.csv、predictions.csv、fit_summary.csv、performance_summary.csv、B_performance_drop.csv、paired_model_differences.csv、feature_drift.csv、domain_descriptives.csv 等。最终完成审计见 COMPLETION_AUDIT.json；只有审计通过才视作交付完成。
'''
    (root/'REPORT.md').write_text(text,encoding='utf-8')
