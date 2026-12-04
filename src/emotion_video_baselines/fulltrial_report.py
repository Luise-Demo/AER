"""Strict presentation/seed pairing, descriptive summaries and paired group CI."""
from __future__ import annotations
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from .common import digest, save_json, stamp
from .train import scores

METRICS=['accuracy','balanced_accuracy','macro_f1','positive_recall','positive_precision',
         'predicted_positive_fraction','positive_to_negative_fraction','positive_false_positive_rate']
CLASS_METRICS=[f'{m}_{c}' for c in range(3) for m in ['precision','recall','f1']]
COUNT_METRICS=['recovered','lost','net_recovered','fp_first10s','fp_fulltrial','new_false_positives','removed_false_positives','net_false_positives']
NAMES={'accuracy':'Accuracy（准确率）','balanced_accuracy':'Balanced Accuracy（平衡准确率）',
       'macro_f1':'Macro-F1（三类 F1 均值）','positive_recall':'正性召回率','positive_precision':'正性精确率',
       'predicted_positive_fraction':'预测正性比例','positive_to_negative_fraction':'真实正性→负性比例',
       'positive_false_positive_rate':'正性假阳性率'}


def metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int);s=scores(y,p)
    positive=y==2;predicted=p==2;negative=~positive
    s.update(positive_recall=float((p[positive]==2).mean()) if positive.any() else np.nan,
        positive_precision=float((y[predicted]==2).mean()) if predicted.any() else np.nan,
        predicted_positive_fraction=float(predicted.mean()),
        positive_to_negative_fraction=float((p[positive]==0).mean()) if positive.any() else np.nan,
        positive_false_positive_rate=float(predicted[negative].mean()) if negative.any() else np.nan)
    return s


def mean_sd(values):
    values=np.asarray(values,dtype=float);a=values[np.isfinite(values)]
    return (float(a.mean()) if len(a) else np.nan,float(a.std(ddof=1)) if len(a)>=2 else np.nan,int(len(a)))


def pair_predictions(cfg):
    from .fulltrial import verify_predictions
    out=Path(cfg['output_root']);d=pd.read_csv(out/'split_manifest.csv');test=d[d.split=='test']
    a=pd.read_csv(out/'first10s_test_predictions.csv');b=pd.read_csv(out/'predictions.csv')
    verify_predictions(a,test);verify_predictions(b,test)
    assert (b.stage=='final').all() and (b.split=='test').all() and (b.condition=='fulltrial').all()
    q=a.merge(b,on=['trial_uid','seed'],how='outer',validate='one_to_one',indicator=True,suffixes=('_first10s','_fulltrial'))
    assert (q._merge=='both').all() and len(q)==2574
    for key in ['group_id','logical_trial_id','video_id','session_id','date','true_label','acquisition_time_beijing']:
        assert (q[key+'_first10s']==q[key+'_fulltrial']).all(),key
        q[key]=q[key+'_first10s'];q=q.drop(columns=[key+'_first10s',key+'_fulltrial'])
    q=q.drop(columns=['_merge'])
    durations=pd.read_csv(out/'input_index.csv')[['trial_uid','duration_seconds','n_samples','bad_channel_count']]
    q=q.merge(durations,on='trial_uid',how='left',validate='many_to_one');assert q.duration_seconds.notna().all()
    positive=q.true_label==2;f=q.predicted_label_first10s==2;g=q.predicted_label_fulltrial==2
    q['correct_first10s']=q.predicted_label_first10s==q.true_label;q['correct_fulltrial']=q.predicted_label_fulltrial==q.true_label
    q['positive_recovered']=positive & ~f & g;q['positive_lost']=positive & f & ~g
    q['new_false_positive']=~positive & ~f & g;q['removed_false_positive']=~positive & f & ~g
    q=q.sort_values(['seed','date','trial_uid']).reset_index(drop=True)
    q.to_csv(out/'paired_predictions.csv',index=False)
    save_json(out/'pairing_checks.json',dict(status='passed',outer_join=True,one_to_one_keys=['trial_uid','seed'],n_pairs=len(q),
        each_seed_n=858,unmatched=0,metadata_identical=True,n_test_groups=855,n_test_dates=12,
        first10s_predictions_sha256=digest(out/'first10s_test_predictions.csv'),fulltrial_predictions_sha256=digest(out/'predictions.csv')))
    return q


def grouped_parts(q,include_session=True):
    yield 'overall','all',q
    for k,g in q.groupby('date',sort=True):yield 'date',str(k),g
    if include_session:
        for k,g in q.groupby('session_id',sort=True):yield 'session',str(k),g


def summarize(q,out):
    seeds=[];counts=[];summaries=[];count_summaries=[];cms=[]
    for scope,key,g in grouped_parts(q):
        unique=g.drop_duplicates('trial_uid');n=len(unique);npos=int((unique.true_label==2).sum())
        base=dict(scope=scope,key=key,n=n,n_groups=unique.group_id.nunique(),n_positive=npos,
            n0=int((unique.true_label==0).sum()),n1=int((unique.true_label==1).sum()),n2=npos,
            sessions=';'.join(map(str,sorted(unique.session_id.unique()))),dates=';'.join(sorted(unique.date.unique())),
            missing_classes=';'.join(str(c) for c in range(3) if not (unique.true_label==c).any()),small_n=n<20)
        agg={**base};count_agg={**base};records=[];cc=[]
        for seed,p in g.groupby('seed',sort=True):
            y=p.true_label.to_numpy();v={}
            for cond in ['first10s','fulltrial']:
                yp=p[f'predicted_label_{cond}'].to_numpy();v[cond]=metrics(y,yp)
                record=dict(**base,seed=seed,condition=cond,**{k:v[cond][k] for k in METRICS+CLASS_METRICS})
                seeds.append(record);records.append(record)
                cm=confusion_matrix(y,yp,labels=[0,1,2]);normalized=np.divide(cm,cm.sum(1)[:,None],out=np.full((3,3),np.nan),where=cm.sum(1)[:,None]>0)
                for i in range(3):
                    for j in range(3):cms.append(dict(scope=scope,key=key,seed=seed,condition=cond,true_label=i,predicted_label=j,count=int(cm[i,j]),row_normalized=normalized[i,j]))
            delta={k:v['fulltrial'][k]-v['first10s'][k] for k in METRICS+CLASS_METRICS}
            record=dict(**base,seed=seed,condition='delta',**delta);seeds.append(record);records.append(record)
            pos=y==2;nonpos=~pos
            c=dict(**base,seed=seed,recovered=int(p.positive_recovered.sum()),lost=int(p.positive_lost.sum()),
                net_recovered=int(p.positive_recovered.sum()-p.positive_lost.sum()),
                fp_first10s=int(((p.predicted_label_first10s==2)&nonpos).sum()),fp_fulltrial=int(((p.predicted_label_fulltrial==2)&nonpos).sum()),
                new_false_positives=int(p.new_false_positive.sum()),removed_false_positives=int(p.removed_false_positive.sum()),
                net_false_positives=int(p.new_false_positive.sum()-p.removed_false_positive.sum()))
            assert c['net_false_positives']==c['fp_fulltrial']-c['fp_first10s']
            if npos:np.testing.assert_allclose(c['net_recovered']/npos,delta['positive_recall'],atol=1e-15,rtol=0)
            else:assert np.isnan(delta['positive_recall']) and c['net_recovered']==0
            counts.append(c);cc.append(c)
        r=pd.DataFrame(records)
        for cond in ['first10s','fulltrial','delta']:
            for m in METRICS+CLASS_METRICS:
                avg,sd,valid=mean_sd(r.loc[r.condition==cond,m])
                agg[f'{cond}_{m}_mean']=avg;agg[f'{cond}_{m}_std']=sd;agg[f'{cond}_{m}_valid_seed_n']=valid
        for m in COUNT_METRICS:
            avg,sd,valid=mean_sd([c[m] for c in cc]);count_agg[m+'_mean']=avg;count_agg[m+'_std']=sd
        summaries.append(agg);count_summaries.append(count_agg)
    seed_df=pd.DataFrame(seeds);summary=pd.DataFrame(summaries);cm_df=pd.DataFrame(cms)
    seed_df.to_csv(out/'per_seed_metrics.csv',index=False);pd.DataFrame(counts).to_csv(out/'positive_change_counts_per_seed.csv',index=False)
    pd.DataFrame(count_summaries).to_csv(out/'positive_change_counts_summary.csv',index=False)
    for scope,name in [('overall','overall_metrics.csv'),('date','per_date_metrics.csv'),('session','per_session_metrics.csv')]:
        summary[summary.scope==scope].to_csv(out/name,index=False)
        seed_df[seed_df.scope==scope].to_csv(out/name.replace('_metrics','_seed_metrics'),index=False)
    cm_df.to_csv(out/'confusion_matrices_per_seed.csv',index=False)
    cm_df[cm_df.scope=='overall'].to_csv(out/'overall_confusion_matrices_per_seed.csv',index=False)
    cm_df[cm_df.scope=='date'].to_csv(out/'per_date_confusion_matrices_per_seed.csv',index=False)
    cm_mean=cm_df.groupby(['scope','key','condition','true_label','predicted_label'],as_index=False).agg(mean_count=('count','mean'),mean_row_normalized=('row_normalized','mean'))
    cm_mean.to_csv(out/'confusion_matrices_seed_mean.csv',index=False)
    return seed_df,summary,pd.DataFrame(count_summaries),cm_df


def bootstrap(q,cfg,out):
    groups=sorted(q.group_id.unique());ng=len(groups);assert ng==855
    gindex={g:i for i,g in enumerate(groups)}
    # [seed, condition, group, true, predicted] counts retain all presentations.
    cube=np.zeros((3,2,ng,3,3),dtype=np.int64)
    for seed,p in q.groupby('seed'):
        ix=p.group_id.map(gindex).to_numpy();y=p.true_label.to_numpy()
        for j,cond in enumerate(['first10s','fulltrial']):
            np.add.at(cube[seed,j],(ix,y,p[f'predicted_label_{cond}'].to_numpy()),1)
    rng=np.random.default_rng(cfg['bootstrap_seed']);weights=np.zeros((cfg['bootstrap_replicates'],ng),dtype=np.int16)
    raw=[]
    for rep in range(cfg['bootstrap_replicates']):
        w=np.bincount(rng.integers(ng,size=ng),minlength=ng);weights[rep]=w
        cm=np.einsum('g,scgij->scij',w,cube);support=cm.sum(-1);pp=cm.sum(-2);tp=np.diagonal(cm,axis1=-2,axis2=-1)
        f1=np.divide(2*tp,support+pp,out=np.zeros_like(tp,dtype=float),where=support+pp>0).mean(-1)
        recall=np.divide(tp[...,2],support[...,2],out=np.full((3,2),np.nan),where=support[...,2]>0)
        assert np.isfinite(recall).all()
        row=dict(replicate=rep,n_presentations=int(cm[0,0].sum()),delta_macro_f1=float((f1[:,1]-f1[:,0]).mean()),delta_positive_recall=float((recall[:,1]-recall[:,0]).mean()))
        for s in range(3):
            for c,cond in enumerate(['first10s','fulltrial']):
                row[f'seed{s}_{cond}_macro_f1']=f1[s,c];row[f'seed{s}_{cond}_positive_recall']=recall[s,c]
        raw.append(row)
    raw=pd.DataFrame(raw);raw.to_csv(out/'bootstrap_replicates.csv',index=False)
    np.savez_compressed(out/'bootstrap_group_weights.npz',weights=weights,group_ids=np.asarray(groups,dtype=str))
    result=[]
    for m in ['macro_f1','positive_recall']:
        effects=[]
        for seed,p in q.groupby('seed'):
            effects.append(metrics(p.true_label,p.predicted_label_fulltrial)[m]-metrics(p.true_label,p.predicted_label_first10s)[m])
        lower,upper=np.quantile(raw['delta_'+m],[.025,.975],method='linear')
        result.append(dict(metric=m,delta_mean=np.mean(effects),ci_lower=lower,ci_upper=upper,delta_pp=100*np.mean(effects),ci_lower_pp=100*lower,ci_upper_pp=100*upper))
    result=pd.DataFrame(result);result.to_csv(out/'bootstrap_intervals.csv',index=False)
    save_json(out/'bootstrap_parameters.json',dict(seed=cfg['bootstrap_seed'],replicates=cfg['bootstrap_replicates'],groups=ng,
        group_draws_per_replicate=ng,resampling='uniform groups with replacement; every group carries all test presentations with multiplicity',
        shared_weights='identical across both conditions and all three seeds',statistic='mean of three seedwise paired metric differences, fulltrial minus first10s',
        percentiles=[2.5,97.5],quantile_method='linear',units_csv='proportion; interval table additionally has percentage points',
        conditioning='current observed test dates/data and three fixed trained model pairs; not new-date/subject/retraining uncertainty',
        min_presentations=int(raw.n_presentations.min()),max_presentations=int(raw.n_presentations.max()),
        weights_sha256=digest(out/'bootstrap_group_weights.npz')))
    return result


def figures(seed_df,summary,cm,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    out=Path(cfg['output_root']);figdir=Path(cfg['report_root'])/'figures';figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors={'first10s':'#3275aa','fulltrial':'#d87a28'};dates=summary[summary.scope=='date'].sort_values('key')
    fig,ax=plt.subplots(figsize=(15,6.8));x=np.arange(len(dates))
    for cond,offset in [('first10s',-.18),('fulltrial',.18)]:
        means=dates[f'{cond}_positive_recall_mean'].to_numpy()*100;sds=dates[f'{cond}_positive_recall_std'].to_numpy()*100
        valid=np.isfinite(means)
        ax.errorbar(x[valid]+offset,means[valid],yerr=sds[valid],fmt='D',capsize=4,color=colors[cond],label=f'{cond}: mean +/- sample SD',markersize=5,zorder=4)
        for si,s in enumerate([0,1,2]):
            p=seed_df[(seed_df.scope=='date')&(seed_df.condition==cond)&(seed_df.seed==s)].set_index('key').loc[dates.key]
            ax.scatter(x+offset+(si-1)*.055,p.positive_recall*100,s=24,marker=['o','s','^'][si],color=colors[cond],alpha=.65,zorder=3)
    for i,r in enumerate(dates.itertuples()):
        delta=f'{r.delta_positive_recall_mean*100:+.1f} pp' if r.n_positive else 'NA'
        ax.text(i,112,f'Pos n={r.n_positive}\nDelta {delta}',ha='center',va='bottom',fontsize=8)
        if not r.n_positive:ax.text(i,4,'NA\nno positive',ha='center',color='#555555',fontsize=9)
        if r.small_n or r.missing_classes:ax.axvspan(i-.47,i+.47,color='#e5e5e5',alpha=.7,zorder=0)
    ax.set_xticks(x,[r.key[5:]+('*' if r.small_n or r.missing_classes else '') for r in dates.itertuples()],rotation=35,ha='right')
    # Sample SD can extend below zero; show the whole error bar, never clip it.
    ax.set_ylabel('Positive recall (%)');ax.set_ylim(-30,128);ax.set_yticks([-20,0,20,40,60,80,100]);ax.set_xlim(-.6,len(dates)-.4)
    ax.axhline(0,color='#777777',linewidth=.7)
    ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left',bbox_to_anchor=(0,1.15),ncol=2,frameon=False)
    fig.suptitle('Paired GRU: training sessions 1-3, testing sessions 4-19\nEach date pools presentations; points = seeds 0/1/2; Delta = fulltrial - first10s',y=.99,fontsize=13)
    fig.text(.07,.025,'Points: circle = seed 0, square = seed 1, triangle = seed 2. SD bars are shown in full, including below zero; these are not confidence intervals.',fontsize=9)
    fig.text(.07,.006,'* Fewer than 20 presentations or missing classes. No-positive dates remain NA. Seed SD describes training randomness, not across-date uncertainty.',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,.91]);fig.savefig(figdir/'daily_positive_recall.png',dpi=180);fig.savefig(figdir/'daily_positive_recall.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,5.4),layout='constrained')
    for ax,cond in zip(axes,['first10s','fulltrial']):
        c=cm[(cm.scope=='overall')&(cm.condition==cond)].groupby(['true_label','predicted_label']).row_normalized.mean().unstack().to_numpy()*100
        im=ax.imshow(c,vmin=0,vmax=100,cmap='Blues');ax.set_xticks(range(3),['Negative','Neutral','Positive']);ax.set_yticks(range(3),['Negative','Neutral','Positive'])
        ax.set_xlabel('Predicted class');ax.set_ylabel('True class');ax.set_title(cond)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{c[i,j]:.2f}%',ha='center',va='center',color='white' if c[i,j]>=55 else 'black',fontweight='bold' if i==2 else 'normal')
        ax.add_patch(Rectangle((-.5,1.5),3,1,fill=False,edgecolor='#d87a28',linewidth=2.5))
    fig.colorbar(im,ax=axes,label='Mean row-normalized percentage',shrink=.85)
    fig.suptitle('Overall confusion matrices: row-normalize each seed, then average seeds 0/1/2\nSame class order and color scale; highlighted row = true positive stimuli',fontsize=12)
    fig.savefig(figdir/'overall_confusion_comparison.png',dpi=180);fig.savefig(figdir/'overall_confusion_comparison.pdf');plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(11,9))
    for s in [0,1,2]:
        h=pd.read_csv(out/'fits'/f'seed_{s}'/'selection'/'history.csv');f=pd.read_csv(out/'fits'/f'seed_{s}'/'final'/'history.csv')
        selected=json.loads((out/'fits'/f'seed_{s}'/'selection'/'complete.json').read_text())['selected_epoch']
        axes[s,0].plot(h.epoch,h.train_loss,label='selection train');axes[s,0].plot(h.epoch,h.val_loss,label='internal validation');axes[s,0].plot(f.epoch,f.train_loss,label='fresh full-source refit',alpha=.7)
        axes[s,0].set_ylabel(f'Seed {s}: CE loss');axes[s,0].legend(fontsize=8)
        axes[s,1].plot(h.epoch,h.val_macro_f1);axes[s,1].axvline(selected,color='darkorange',ls='--',label=f'selected={selected}');axes[s,1].set_ylabel('Internal validation Macro-F1');axes[s,1].legend()
    for ax in axes[-1]:ax.set_xlabel('Epoch')
    fig.suptitle('Fulltrial development selection and fresh source-only refit (not test results)');fig.tight_layout()
    fig.savefig(figdir/'training_curves.png',dpi=160);plt.close(fig)


def fmt(mean,sd,scale=100):
    if not np.isfinite(mean):return 'NA'
    return f'{mean*scale:.2f} ± {sd*scale:.2f}' if np.isfinite(sd) else f'{mean*scale:.2f} ± NA'


def main_tables(summary,intervals):
    r=summary[summary.scope=='overall'].iloc[0];ci=intervals.set_index('metric')
    lines=['| 指标 | first10s（%） | fulltrial（%） | 配对 Δ（百分点） | Δ 的 95% 区间（百分点） |','|---|---:|---:|---:|---:|']
    for m in METRICS:
        a=fmt(r[f'first10s_{m}_mean'],r[f'first10s_{m}_std']);b=fmt(r[f'fulltrial_{m}_mean'],r[f'fulltrial_{m}_std']);delta=fmt(r[f'delta_{m}_mean'],r[f'delta_{m}_std'])
        interval=f'[{ci.loc[m,"ci_lower_pp"]:.2f}, {ci.loc[m,"ci_upper_pp"]:.2f}]' if m in ci.index else '—'
        lines.append(f'| {NAMES[m]} | {a} | {b} | {delta} | {interval} |')
    overall='\n'.join(lines)
    lines=['| 北京时间日期 | n | 正性 n | first10s 正性召回率 | fulltrial 正性召回率 | Δ 召回率 | first10s Macro-F1 | fulltrial Macro-F1 | Δ Macro-F1 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in summary[summary.scope=='date'].sort_values('key').iterrows():
        values=[fmt(r[f'{c}_{m}_mean'],r[f'{c}_{m}_std']) for m in ['positive_recall','macro_f1'] for c in ['first10s','fulltrial','delta']]
        flag='*' if r.small_n or r.missing_classes else ''
        lines.append('| '+ ' | '.join([r.key+flag,str(r.n),str(r.n_positive)]+values)+' |')
    return overall,'\n'.join(lines)


def write_report(cfg,summary,counts,intervals):
    out=Path(cfg['output_root']).resolve();report=Path(cfg['report_root']).resolve();report.mkdir(parents=True,exist_ok=True)
    overall,daily=main_tables(summary,intervals);r=summary[summary.scope=='overall'].iloc[0];c=counts[counts.scope=='overall'].iloc[0]
    selected=pd.read_csv(out/'selected_epochs.csv');dur=pd.read_csv(out/'duration_statistics.csv');smoke=json.loads((out/'smoke.json').read_text())
    seed_results=pd.read_csv(out/'per_seed_metrics.csv').query("scope=='overall' and condition!='delta'")
    seed_display=seed_results[['condition','seed']+METRICS].copy()
    seed_display[METRICS]=seed_display[METRICS]*100
    order=pd.read_csv(out/'session_time_order.csv');date=summary[summary.scope=='date'];valid=date[date.n_positive>0]
    high=valid.sort_values('delta_positive_recall_mean',ascending=False).head(3);low=valid.sort_values('delta_positive_recall_mean').head(3)
    def day_description(frame):return '；'.join(f'{r.key}：Δ {r.delta_positive_recall_mean*100:+.2f} pp，正性 n={r.n_positive}' for r in frame.itertuples())
    text=f'''# 完整 trial 与前 10 秒：前三个 session 训练 GRU 配对实验

## 本轮执行内容、配置代号与完成状态

本轮实际完成两种输入方案的配对比较：复用既有 first10s（前 10 秒）最终预测，新增完整 trial（每次视频呈现完整 EEG）的 3 次内部选轮数和 3 次全来源重新训练，随后评估相同的 858 次测试呈现，并做 2000 次逻辑组级配对 bootstrap（有放回重采样）。每种方案的三个 seed 是初始化与训练随机数种子 0/1/2，不是三个被试。旧实验文件保持原样。正式拟合 6/6 完成，测试预测 2574/2574；smoke test（小规模流程检查）仅用于开发检查，不计入测试成绩。

新增配置完整代号 **gru_first3_sessions_fulltrial**：`gru` 是门控循环单元（GRU）模型；`first3_sessions` 表示真实采集时间最早的三个 session（采集会话）提供训练和内部验证数据；`fulltrial` 表示训练、验证和测试均使用每次呈现从第一点至最后一点的 EEG。运行 ID `20261124_gru_first3_sessions_fulltrial` 的 `20261124` 是本轮运行标识日期，不是数据采集日期。对照仅指 `{cfg['first10s_run']}` 中配置 `gru_first3_sessions` 的前三个 session 前 10 秒 GRU，未混入其他协议、Dummy 或模型。

同一批测试呈现上，完整输入相对前 10 秒的 Accuracy（总体准确率）变化 {r.delta_accuracy_mean*100:+.2f} 个百分点（pp）、Macro-F1（固定三类 F1 的等权平均；F1 为精确率与召回率的调和平均）变化 {r.delta_macro_f1_mean*100:+.2f} pp、正性召回率（真实正性中正确识别的比例）变化 {r.delta_positive_recall_mean*100:+.2f} pp。每个模型平均净找回正性 {c.net_recovered_mean:.2f} 次，净新增误报 {c.net_false_positives_mean:.2f} 次。详细结果如下。

## 数据约定、样本审计和固定划分

一次 trial 是一次视频呈现，使用全局唯一 `trial_uid`。`group_id` 是按同一视频或同一 (session_id, trial_id) 的重复关系建立的连通逻辑组，不能把 trial_id 单独当全局标识。标签顺序固定为 0=negative（负性）、1=neutral（中性）、2=positive（正性）；它是视频刺激类别，不是主观情绪评分。被试身份未独立确认，不声称跨被试泛化。

直接逐字节复制原 split_manifest.csv，SHA256 为 `{digest(out/'split_manifest.csv')}`。原始数据复算连通分组及分区交叉检查通过，无训练/内部验证/测试组泄漏；原排除清单为空，本轮没有额外筛选。前三个 session 共 163 次呈现（55/54/54 三类），内部训练 130 次、内部验证 33 次。测试 sessions 4–19 共 858 次呈现、855 个逻辑组、12 个北京时间日期，类别 289/282/287。三 seed 使用相同划分。各次呈现日期与 start_time 转 Asia/Shanghai 一致，同日多 session 合并，跨日 session 按呈现拆分。

来源和测试共享 2026-10-26；来源最后记录结束于 14:58:30.960，测试首记录始于 15:10:28.280。因此是“前三个 session → 后续 session”，不是严格日期互斥协议。两个重复组跨日，逐日组数之和不等于整体独立组数，整体 bootstrap 仍按 855 组操作。

{order[['session_id','first_time','last_time','n','n0','n1','n2','role']].to_markdown(index=False)}

旧预测已按 GRU、seed 0/1/2 筛选，验证最终 checkpoint 来源及完整测试覆盖，按 seed 用独立 sklearn 复算再取平均：Accuracy 37.8399378399%、Macro-F1 33.5742107213%、正性召回率 16.3763066202%，符合请求的显示值。所有历史输出、配置、日志和 checkpoint 的哈希在新实验前后均核对保留。

## 输入与模型实现

每个 HDF5 完整读取 data=[59,n_samples]，核对 float32、有限值、采样数、200 Hz、通道名称顺序及标签。全部 1021 次呈现的完整输入前 2000 点与原缓存按 float32 微伏/100 缩放后逐值相同，最大绝对误差为 0。保留全部 59 通道及已标坏道波形；不重复滤波、CAR 或重采样，无测试 session 标准化或适配。坏道数仅记录，不输入模型。

模型沿用单向、单层 GRU，hidden_size=64，时间均值池化及三类线性头，共 24,195 个参数。批输入为 [batch,59,Tmax]，内部转 [batch,Tmax,59]。采用密集单向递归加真实长度掩码，与 packed sequence 在有效前缀上等价：未来补齐不会反馈到先前有效状态，池化只求有效时间点的均值。每次调用不提供历史隐藏状态，默认各呈现初始状态为零。完整时间轴参与反向传播；无截断、降采样、分块截断反传或长度分桶。批内以呈现等权交叉熵平均，长 trial 不按时间点数额外加权。

预先固定概率绝对容差 1e-5、相对容差 0。训练侧 smoke 的单独/混合长序列、额外非零 padding、批次反序、状态重置及旧模型同权前缀比较均通过，最大概率差 {max(smoke['max_errors'].values()):.3g}。padding 输入梯度严格为零，有效首时间点梯度非零。12 个训练样本的 50 步开发检查，前 5 步平均 loss={smoke['first5_loss']:.6f}，末 5 步={smoke['last5_loss']:.6f}，未用于正式选轮数或测试结论。

## 训练与选择

保持原 Adam、学习率 0.001、有效 batch size 32、weight decay=0、梯度裁剪范数 5、float32，无 AMP/TF32。cudnn deterministic=True、benchmark=False，线程数 2；随机种子（seed）为 0/1/2，沿用每轮 NumPy permutation 的呈现打乱机制。无新增超参数搜索。每个 seed 初始参数哈希还与旧实验一致。

内部选轮数最多 100 轮、patience=15（连续 15 轮未严格改善即停），以未舍入验证 Macro-F1 选择，平局保留最早轮；正性召回率不参与选择。再以对应原 seed 重新初始化模型和优化器，用全部 163 次来源呈现训练所选轮数，不额外早停。三份最终 checkpoint 均先保存并封存 SHA256，之后才开始 fulltrial 测试推理。eval 模式、argmax 分类，三 seed 独立计算，不做概率集成或阈值调整。

{selected[['seed','selected_epoch','epochs_executed','best_val_macro_f1','fit_seconds','peak_cuda_memory_bytes']].to_markdown(index=False)}

上表为内部选择阶段；最终重训轮数恰好等于 selected_epoch，阶段耗时另见各 final/complete.json。测试 checkpoint 以反序和 batch size 17 重载回放，通过 1e-5 概率容差；不改变模型状态。训练/选择曲线如下，均非测试曲线：

![训练与内部验证曲线]({report/'figures/training_curves.png'})

## 指标与 NA 约定

Accuracy 为呈现正确率；Balanced Accuracy 为**实际出现的真实类别**召回率均值；Macro-F1 为固定 [0,1,2] 三类 F1 的等权平均，缺类或零分母沿用原实现记 0。每类 precision/recall/F1 的原始固定类别口径也写入 CSV。单独报告的“正性召回率”为正性中正确预测正性的比例，无真实正性时 NA；“正性精确率”为预测正性中真实正性的比例，无正性预测时 NA；“正性假阳性率”为真实非正性中预测正性的比例。预测正性比例以全部呈现为分母；正性→负性比例以真实正性为分母。

NA 是无定义，不以 0 替代。每个条件只对有限值 seed 求均值，并保存 valid_seed_n；样本标准差 SD 用 ddof=1，至少两个有效 seed 才定义。配对 Δ 固定为 fulltrial−first10s，先在每个 seed 计算，仅纳入两侧均有定义的配对，之后求均值和 SD；不相减不同有效 seed 集合的均值。所有 CSV 保留完整浮点精度，比例默认存 0–1，Δ 也为比例差，bootstrap 区间表另有 pp 列；本报告比例显示百分数、Δ 显示百分点（pp）。seed SD 仅表示三次训练随机性，不是跨日期置信区间。

## 整体配对结果

整体先合并所有后续 session 的 858 次呈现，逐 seed 计算，再算三个 seed 的均值 ± 样本 SD；不是逐日平均。

{overall}

逐 seed 整体结果如下，比例列均为百分数（NaN 为无定义）：

{seed_display.to_markdown(index=False)}

关键异常是 fulltrial 的 seed 0 和 2 在整个测试集中没有任何正性预测，正性召回率均为 0，而 seed 1 为 55.05%。这不是训练进程失败，而是当前固定训练规则下的分类行为，已完整保留，未据此改配置或挑 seed。fulltrial 正性精确率只有 seed 1 有定义：33.76%，valid_seed_n=1，SD=NA；first10s 的精确率均值 29.36% ± 2.56 pp 来自全部三个 seed。精确率配对 Δ=+7.29 pp **仅比较 seed 1**（first10s 26.47% → fulltrial 33.76%），不是 33.76−29.36。不能把有效 seed 集合不同的条件均值当作三模型一致改善。

就整体分类而言，Accuracy 上升、Macro-F1 下降，完整输入没有带来一致的三类均衡收益。当前观察数据和三个固定模型对条件下，Macro-F1 的配对区间全为负；正性召回率区间跨 0，且配对 Δ 的 seed SD 高达 42.92 pp，不支持“正性召回稳定改善”的结论。平均净找回 5.67 次、净新增误报 −7.00 次也掩盖明显异质性：seed 1 净找回 140 次但净增 260 次误报，另两 seed 因不输出正性同时丢失正确正性并消除误报。

bootstrap（有放回重采样）使用固定 seed={cfg['bootstrap_seed']}、2000 次，每次从 855 个逻辑组抽 855 个组，携带每组全部呈现，重复抽中保留重复权重。两条件与三个 seed 使用完全相同权重；分别算六个模型的指标，再平均三个配对 Δ，不平均概率、不投票、不将 seed 合为新样本。95% 区间取 Δ 分布 2.5%/97.5% 分位数。此区间条件于当前观察到的测试日期/呈现及三个固定训练模型对，不代表未来日期、新被试或重新训练的全部不确定性。仅整体两个预定指标报告区间，逐日是描述性分析。

## 正性找回与误报

找回数指真实正性在 first10s 错、fulltrial 对；丢失数反之；净找回=找回−丢失。误报指真实非正性被预测为正性；净新增误报=新增−消除=FP_fulltrial−FP_first10s。逐 seed 自动验证净找回/287 等于正性召回率 Δ。

{pd.read_csv(out/'positive_change_counts_per_seed.csv').query("scope=='overall'")[['seed']+COUNT_METRICS].to_markdown(index=False)}

三个 seed 平均：找回 {c.recovered_mean:.2f}、丢失 {c.lost_mean:.2f}、净找回 **{c.net_recovered_mean:.2f} 次**；原假阳性 {c.fp_first10s_mean:.2f}、完整输入假阳性 {c.fp_fulltrial_mean:.2f}、新增 {c.new_false_positives_mean:.2f}、消除 {c.removed_false_positives_mean:.2f}、净新增 **{c.net_false_positives_mean:.2f} 次**。这些小数是三个模型对相同测试呈现的平均次数，不能把 seed 计数累加为独立样本。需同时结合上表精确率、假阳性率及预测正性比例评价召回变化，不能只看找回数。

## 全部 12 个测试日期

每日先将当天所有呈现合并，逐 seed 重算；不平均 session F1。表中条件为 %、Δ 为 pp，均是均值 ± 样本 SD。星号表示 n<20 或缺类。2026-10-30 仅一个负性呈现，保留；无真实正性，召回率及相关 Δ 为 NA。其 Macro-F1 仍含固定三类，Balanced Accuracy 只平均当天出现的负性召回率。每天的其他指标、每类指标、有效 seed 数、session 覆盖和组数见 per_date_metrics.csv。

{daily}

正性召回率变化相对较高的日期：{day_description(high)}。变化相对较低的日期：{day_description(low)}。这些为完整日期表的描述性排序，不筛选“显著日期”。各日期正性数约十几至三十几，单个错误会影响每日比例；10-30 的单样本结果不能支持正性判断。

![每日正性召回率配对图]({report/'figures/daily_positive_recall.png'})

图中两条件并列，点为三个 seed，菱形为均值，误差线为 seed 间样本 SD；标注正性样本数及平均配对 Δ。灰色星号日期为小样本/缺类；缺正性留空标 NA。无逐日显著性检验。

![整体混淆矩阵比较]({report/'figures/overall_confusion_comparison.png'})

混淆矩阵先按每个 seed 的真实类别逐行归一化，再对三个 seed 算术平均；两个面板使用相同 [负性、中性、正性] 顺序和 0–100% 色标。橙框为真实正性，分别标出预测为负性、中性、正性的比例。每 seed 原始计数及归一化矩阵单独保存，没有把三个 seed 当作三批测试样本。

## 完整时长分布与解释边界

{dur.to_markdown(index=False)}

时长单位为秒；P25/P75 为四分位数。internal_train 与 internal_val 合并即 source_all，四个分区不能累加成独立数据总量。完整输入覆盖 10.005–60.175 秒；两条件每次呈现权重相同，但可用时间点数及池化范围不同。

source 全量平均 23.55 秒、中位数 18.665 秒；test 平均 23.36 秒、中位数 18.285 秒，均明显长于 10 秒对照。来源三类平均时长分别为 23.37/23.66/23.63 秒，测试为 23.10/23.57/23.42 秒，均值差异不大，但这不能排除视频内容与时长相关的混杂。描述性地，正性召回变化较大正值见 10-26、11-10，负值见 10-27、10-28；Macro-F1 下降较大见 10-28、11-16、11-09。10-30 的 Macro-F1 上升只来自一个负性样本，不作为改善证据。

本实验比较两个分别训练的输入方案，完整 EEG 同时改变训练、验证和测试可用信号、平均池化范围及内部验证选择的轮数。结果不能归因为“仅测试时多看后半段”的单一作用。视频时长/类别、视频集合、采集条件、坏道和呈现顺序可能构成混杂；本轮没有把时长当主模型特征，也不能排除模型从完整信号间接利用与时长相关的线索。每日分数波动不能直接解释为神经动力学漂移，视频类别识别不能等同于主观情绪识别。重复 seed 不是不同被试，session 也不是被试。

## 复现与交付

在项目根目录执行：

```bash
./run.sh -m src.emotion_video_baselines.fulltrial prepare
bash src/emotion_video_baselines/run_fulltrial.sh run
./run.sh -m src.emotion_video_baselines.fulltrial audit
```

使用独立配置 `{Path('configs/emotion_video_baselines/gru_first3_sessions_fulltrial.json').resolve()}`。训练按阶段保存 RNG、优化器、最后 checkpoint 和完成标记，支持中断续跑；已完成拟合不会重复执行。prepare 复用固定划分，不重划分。已有实现锁禁止静默修改训练实现。

输出目录：{out}

报告目录：{report}

关键文件：baseline_audit.json、baseline_artifact_hashes.json、split_manifest.csv、leakage_checks.json、excluded_presentations.csv、input_index.csv、prepared.json、smoke.json、selected_epochs.csv、fits/、training_seal.json、environment.json、predictions.csv、paired_predictions.csv、pairing_checks.json、overall_metrics.csv、per_date_metrics.csv、per_session_metrics.csv、per_seed_metrics.csv、positive_change_counts_per_seed.csv、positive_change_counts_summary.csv、duration_statistics.csv、bootstrap_replicates.csv、bootstrap_group_weights.npz、bootstrap_parameters.json、bootstrap_intervals.csv、confusion_matrices_per_seed.csv、metric_conventions.json、COMPLETION_AUDIT.json。正式失败和未完成项目以完成审计为准；开发检查与正式测试结果分开。

工程记录：首次 smoke 在推理检查后未切回 train 模式，cuDNN 拒绝执行反向传播；正式训练前已增加 model.train() 并重跑通过，原日志、修改前代码及哈希保存在 engineering_logs/。此修复未改变模型、配置、选轮数规则，发生在任何正式拟合或 fulltrial 测试推理之前。环境未安装 pytest，改用标准库 unittest 执行三个针对性检查，全部通过，无安装或环境修改。正式 6 次拟合及测试推理没有失败；无未完成项目。
'''
    (report/'REPORT.md').write_text(text,encoding='utf-8')
    (report/'FINAL_TABLES.md').write_text(overall+'\n\n'+daily+'\n',encoding='utf-8')


def audit(cfg):
    from .fulltrial import check_lock
    import torch
    check_lock(cfg);out=Path(cfg['output_root']);q=pd.read_csv(out/'paired_predictions.csv');seed=pd.read_csv(out/'per_seed_metrics.csv');verified=0
    for p,sha in json.loads((out/'baseline_artifact_hashes.json').read_text()).items():assert digest(p)==sha,p
    assert digest(out/'full_eeg_scaled.npy')==json.loads((out/'prepared.json').read_text())['cache_sha256']
    seal=json.loads((out/'training_seal.json').read_text());began=json.loads((out/'evaluation_started.json').read_text())
    assert pd.Timestamp(seal['created_at'])<=pd.Timestamp(began['started_at'])
    assert began['training_seal_sha256']==digest(out/'training_seal.json')
    source=pd.read_csv(out/'split_manifest.csv').query("split=='source'")
    for s in cfg['seeds']:
        folder=out/'fits'/f'seed_{s}';h=pd.read_csv(folder/'selection'/'history.csv',float_precision='round_trip')
        chosen=int(h.loc[h.val_macro_f1.idxmax(),'epoch']);best=torch.load(folder/'selection'/'best.pt',map_location='cpu',weights_only=False)
        final=torch.load(folder/'final'/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert chosen==best['epoch']==final['epoch']==seal['selected_epochs'][str(s)]
        assert best['n_train']==130 and best['n_val']==33 and final['n_train']==163
        assert set(final['source_trial_uids'])==set(source.trial_uid) and final['initial_state_sha256']==best['initial_state_sha256']
        assert digest(folder/'final'/'checkpoint.pt')==seal['final_checkpoints'][str(s)]
        assert len(pd.read_csv(folder/'final'/'history.csv'))==chosen
        if len(h)<100:assert len(h)-chosen==15
    for scope,key,g in grouped_parts(q):
        for s,p in g.groupby('seed'):
            computed={}
            for cond in ['first10s','fulltrial']:
                y=p.true_label.to_numpy();yp=p[f'predicted_label_{cond}'].to_numpy()
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    independent=[accuracy_score(y,yp),balanced_accuracy_score(y,yp),f1_score(y,yp,labels=[0,1,2],average='macro',zero_division=0)]
                r=seed[(seed.scope==scope)&(seed.key.astype(str)==key)&(seed.seed==s)&(seed.condition==cond)].iloc[0]
                np.testing.assert_allclose(r[METRICS[:3]].to_numpy(dtype=float),independent,atol=1e-14,rtol=0)
                positive=y==2;pp=yp==2
                independent_pos=[float((yp[positive]==2).mean()) if positive.any() else np.nan,float((y[pp]==2).mean()) if pp.any() else np.nan]
                np.testing.assert_allclose(r[['positive_recall','positive_precision']].to_numpy(dtype=float),independent_pos,atol=1e-14,rtol=0,equal_nan=True)
                computed[cond]=r[METRICS].to_numpy(dtype=float);verified+=1
            delta=seed[(seed.scope==scope)&(seed.key.astype(str)==key)&(seed.seed==s)&(seed.condition=='delta')].iloc[0]
            np.testing.assert_allclose(delta[METRICS].to_numpy(dtype=float),computed['fulltrial']-computed['first10s'],atol=1e-14,rtol=0,equal_nan=True)
    # Verify aggregate support, sample SD and paired-delta summaries, including NA.
    summary_rows=0
    for scope,name in [('overall','overall_metrics.csv'),('date','per_date_metrics.csv'),('session','per_session_metrics.csv')]:
        table=pd.read_csv(out/name)
        for _,r in table.iterrows():
            for cond in ['first10s','fulltrial','delta']:
                part=seed[(seed.scope==scope)&(seed.key.astype(str)==str(r.key))&(seed.condition==cond)]
                assert len(part)==3
                for m in METRICS+CLASS_METRICS:
                    values=part[m].dropna().to_numpy();n=len(values)
                    mean=float(values.mean()) if n else np.nan;sd=float(values.std(ddof=1)) if n>=2 else np.nan
                    assert r[f'{cond}_{m}_valid_seed_n']==n
                    np.testing.assert_allclose([r[f'{cond}_{m}_mean'],r[f'{cond}_{m}_std']],[mean,sd],atol=1e-14,rtol=0,equal_nan=True)
                summary_rows+=1
    # Independently replay saved group bootstrap weights for boundary/random reps.
    weights=np.load(out/'bootstrap_group_weights.npz');raw=pd.read_csv(out/'bootstrap_replicates.csv')
    assert weights['weights'].shape==(2000,855) and (weights['weights'].sum(1)==855).all()
    lookup={g:i for i,g in enumerate(weights['group_ids'])}
    for rep in [0,1,47,999,1999]:
        effects=[];nobs=None
        for s,p in q.groupby('seed'):
            w=weights['weights'][rep,p.group_id.map(lookup).to_numpy()];nobs=int(w.sum());v=[]
            for cond in ['first10s','fulltrial']:
                cm=confusion_matrix(p.true_label,p[f'predicted_label_{cond}'],labels=[0,1,2],sample_weight=w)
                f1=f1_score(p.true_label,p[f'predicted_label_{cond}'],labels=[0,1,2],average='macro',zero_division=0,sample_weight=w)
                v.append([f1,cm[2,2]/cm[2].sum()])
            effects.append(np.asarray(v[1])-v[0])
        np.testing.assert_allclose(np.mean(effects,axis=0),raw.loc[rep,['delta_macro_f1','delta_positive_recall']].to_numpy(dtype=float),atol=1e-14,rtol=0)
        assert nobs==raw.loc[rep,'n_presentations']
    result=dict(status='passed',created_at=stamp(),formal_fits_completed=6,formal_fits_expected=6,formal_failures=[],unfinished=[],
        development_issue='Initial smoke backward attempted in eval mode; corrected before formal fits; engineering_logs retained',
        smoke_only_development=True,baseline_artifacts_unchanged=True,independent_sklearn_metric_rows=verified,aggregate_rows_verified=summary_rows,
        paired_rows=len(q),each_seed_presentations=858,paired_groups=855,dates=12,bootstrap_replicates=2000,
        bootstrap_independent_replays=5,all_finals_sealed_before_test=True,checkpoint_replay=json.loads((out/'checkpoint_replay.json').read_text()))
    save_json(out/'COMPLETION_AUDIT.json',result)
    print((out/'COMPLETION_AUDIT.json').read_text(),flush=True)


def analyze(cfg):
    out=Path(cfg['output_root']);report=Path(cfg['report_root']);report.mkdir(parents=True,exist_ok=True)
    q=pair_predictions(cfg);seed,summary,counts,cm=summarize(q,out);intervals=bootstrap(q,cfg,out)
    save_json(out/'metric_conventions.json',dict(class_order=[0,1,2],macro_f1='fixed three labels; undefined class F1=0; zero_division=0',
        balanced_accuracy='mean recall of true classes present only',positive_label=2,
        positive_recall='TP2 / true positive count; NA if no true positives',positive_precision='TP2 / predicted positive count; NA if no predictions positive',
        positive_to_negative_fraction='count(y=2,p=0) / count(y=2); NA for empty denominator',
        positive_false_positive_rate='count(y!=2,p=2) / count(y!=2)',
        summaries='per-seed metrics then arithmetic mean and sample SD ddof=1; main pooled over all test presentations, daily pooled by Beijing date',
        na_policy='mean over finite seeds, SD only if at least 2; valid_seed_n saved for each; delta only jointly defined pairs',
        delta='fulltrial - first10s for each seed, then mean and sample SD; no subtraction of differently supported means',
        presentation_unit='each unique trial_uid, equal weight',counts='seedwise counts and mean model counts; never sum seeds as new test samples',
        csv_units='proportions except counts; bootstrap_intervals additionally includes _pp columns',
        confusion='each seed row-normalized by true class, then arithmetic mean over seeds; absent true rows NA',
        comparison='separately trained input schemes; no ensemble; all12 dates retained'))
    figures(seed,summary,cm,cfg);write_report(cfg,summary,counts,intervals);audit(cfg)
    save_json(out/'analysis_implementation.json',dict(code=str(Path(__file__).resolve()),sha256=digest(__file__)))
    snapshot=out/'source_snapshot';import shutil;shutil.copy2(__file__,snapshot/Path(__file__).name)
    paths=[p for p in out.rglob('*') if p.is_file() and p.name not in ['delivery_manifest.json','controller.lock'] and not p.name.endswith('.log') and 'matplotlib_cache' not in str(p)]
    paths+= [p for p in report.rglob('*') if p.is_file()]
    paths+= [Path('configs/emotion_video_baselines/gru_first3_sessions_fulltrial.json'),Path(__file__),
        Path(__file__).with_name('fulltrial.py'),Path(__file__).with_name('run_fulltrial.sh'),Path(__file__).with_name('README_fulltrial.md'),
        Path('tests/emotion_video_baselines/test_fulltrial.py')]
    save_json(out/'delivery_manifest.json',dict(status='complete',created_at=stamp(),files={str(p.resolve()):digest(p) for p in paths}))
