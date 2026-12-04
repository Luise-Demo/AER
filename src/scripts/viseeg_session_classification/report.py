"""Static scientific figures, complete negative results, and Chinese report."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .score import METRICS,COMPARISONS

COLORS=dict(zip(METHODS,['#555555','#0072B2','#009E73','#D55E00','#CC79A7','#E69F00']))
LABELS={'Frozen':'A Frozen','Moments':'B Moments','G5':'C G5','KDstudent':'D Teacher–student','E-step':'E-step','E-label':'E-label'}
CLASSES={'position5':['Center','Up','Down','Left','Right'],'rotation5':['0°','+45°','−45°','+90°','−90°'],'brightness4':['L1','L2','L3','L4']}

def fmt(mean,sd,scale=100):
    return 'NA' if pd.isna(mean) else f'{mean*scale:.2f} ± {sd*scale:.2f}'

def md_table(frame):
    # No optional tabulate dependency required.
    clean=frame.copy().astype(object).where(pd.notna(frame),'NA')
    return '| '+' | '.join(map(str,clean.columns))+' |\n|'+'|'.join(['---']*len(clean.columns))+'|\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in clean.itertuples(index=False,name=None))+'\n'

def savefig(fig,report,name):
    fig.savefig(report/f'{name}.png',dpi=190,bbox_inches='tight');fig.savefig(report/f'{name}.pdf',bbox_inches='tight');plt.close(fig)

def budget_table(c,out):
    records=[]
    for task in c['tasks']:
        rows=pd.read_csv(out/'source/training_rows.csv');rows=rows[rows.task==task];val_n=int((rows.stage=='validation').sum())
        for seed in c['seeds']:
            root=out/'training'/task/f'seed{seed}'
            for p in sorted(root.rglob('complete.json')):
                receipt=read(p);folder=p.parent;name=str(folder.relative_to(root));teacher=name.startswith('teachers/')
                if teacher:
                    session=folder.parent.name;planfile=root/'teachers'/f'{session}_paired_plan.csv';pool='F';local_n=int(((rows.session==session)&(rows.stage=='L')).sum());validation_n=0
                else:
                    planfile=root/('base_plan.csv' if name=='base' else 'g5_plan.csv' if name=='g5' else 'student_shared_plan.csv');pool='F' if name in ('base','g5') else 'S';local_n=0;validation_n=0 if name=='E_supervised' else val_n
                plan=pd.read_csv(planfile).iloc[:receipt['actual_steps']];ids=[x for values in plan.source_array_indices for x in json.loads(values)];unique=len(set(ids));log=pd.read_csv(folder/'training_log.csv')
                executed=[]
                for line in (folder/'executed_updates.jsonl').read_text().splitlines():
                    event=json.loads(line)
                    if event['event']=='update':executed.append(event)
                records.append(dict(task=task,seed=seed,trajectory=name,pool=pool,completed_steps=receipt['actual_steps'],executed_updates_including_retries=len(executed),gradient_exposures=receipt['gradient_label_exposures'],actual_exposures_including_retries=sum(e['gradient_label_exposures'] for e in executed),unique_gradient_trials=unique,repeated_gradient_exposures=len(ids)-unique,selected_step=receipt['selected_step'],selected_validation_CE=receipt['selected_validation_ce'],source_validation_trial_inferences=validation_n*len(log),local_L_trial_inferences=local_n*len(log),elapsed_seconds=receipt['elapsed_seconds'],total_parameters=receipt['parameters_total'],trainable_parameters=receipt['parameters_trainable'],peak_GPU_bytes=receipt['peak_gpu_bytes'],common_cost=name in ('base','g5'),lambda_search=name.startswith('KD_lambda')))
    frame=pd.DataFrame(records);frame.to_csv(out/'scoring/computation_budget.csv',index=False)
    extra=[]
    for task in c['tasks']:
        eligible=pd.read_csv(out/'teacher_eligibility.csv');eligible=eligible[(eligible.task==task)&eligible.teacher_eligible]
        for seed in c['seeds']:
            match=read(out/'training'/task/f'seed{seed}'/'exposure_matching.json')
            extra.append(dict(task=task,seed=seed,**{k:v for k,v in match.items() if not isinstance(v,list)},teacher_soft_inference_unique_trials=int(eligible.S_n.sum()),soft_inference_gradient_exposures=0,teacher_fitting_unique_trials=int(eligible.F_n.sum()),student_unique_trials=int(pd.read_csv(out/'source/training_rows.csv').query('task == @task and stage == "S"').shape[0])))
    pd.DataFrame(extra).to_csv(out/'scoring/exposure_matching.csv',index=False)
    return frame

def report_all(c,out,report):
    score=out/'scoring';metrics=pd.read_csv(score/'metrics.csv');daily=pd.read_csv(score/'per_date_summary.csv');overall=pd.read_csv(score/'overall_summary.csv');pairs=pd.read_csv(score/'paired_differences.csv');pairsum=pd.read_csv(score/'paired_summary.csv');contrib=pd.read_csv(score/'class_contributions.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    dates=[c['source_date'],*c['target_dates']];positions=np.arange(3)
    for task in c['tasks']:
        fig,axes=plt.subplots(1,2,figsize=(13,4.6),sharex=True)
        for ax,metric,title in zip(axes,['accuracy','balanced_accuracy'],['Accuracy','Balanced accuracy']):
            for j,method in enumerate(METHODS):
                g=daily[(daily.task==task)&(daily.method==method)].set_index('date').loc[dates]
                ax.errorbar(positions+(j-2.5)*.018,g[metric+'_mean']*100,yerr=g[metric+'_std']*100,color=COLORS[method],label=LABELS[method],marker='o',linewidth=1.6,capsize=3)
            ns=daily[(daily.task==task)&(daily.method=='Frozen')].set_index('date').loc[dates,'n'].tolist()
            ax.set_xticks(positions,[f'{date[5:]}\n'+('Source holdout' if i==0 else 'Target')+f'\nn={int(n)}' for i,(date,n) in enumerate(zip(dates,ns))]);ax.set_ylabel(title+' (%)');ax.axhline(100/len(c['tasks'][task]),color='#999',ls='--',label='Uniform random');ax.grid(alpha=.2)
        axes[1].legend(loc='upper left',bbox_to_anchor=(1.01,1),fontsize=9);fig.suptitle(f'{task}: pooled trials within date, seed mean ± sample SD');fig.tight_layout();savefig(fig,report,task+'_date_performance')
    # Main position class recall heatmaps, same range and explicit seed values in CSV.
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    for ax,date in zip(axes,c['target_dates']):
        a=daily[(daily.task=='position5')&(daily.date==date)].set_index('method').loc[METHODS]
        values=a[[f'recall_{i}_mean' for i in range(5)]].to_numpy()*100
        im=ax.imshow(values,vmin=0,vmax=100,cmap='viridis',aspect='auto')
        ax.set_xticks(range(5),CLASSES['position5']);ax.set_yticks(range(6),[LABELS[m] for m in METHODS]);ax.set_title(date)
        for i in range(6):
            for j in range(5):ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white' if values[i,j]<55 else 'black')
    fig.colorbar(im,ax=axes,label='Recall (%)',shrink=.8);fig.suptitle('Position: class recall, seed mean');savefig(fig,report,'position5_class_recall')
    metrics[(metrics.task=='position5')&(metrics.level=='target_date')].to_csv(report/'position5_class_recall_seed_values.csv',index=False)
    # Include empty/short missing-class sessions as NA, never as zero gain.
    pos=pairs[(pairs.task=='position5')&(pairs.level=='target_session')]
    sessions=pd.read_csv(out/'session_order.csv').query('source == False').session.tolist()
    selected=[COMPARISONS[i] for i in (0,1,3,4)];fig,axes=plt.subplots(1,4,figsize=(15,7),sharey=True)
    for ax,(a,b) in zip(axes,selected):
        g=pos[pos.comparison==a+' - '+b];agg=g.groupby('session').balanced_accuracy.agg(['mean','std']).reindex(sessions)
        ax.axvline(0,color='#777',lw=1);ax.errorbar(agg['mean'],range(len(sessions)),xerr=agg['std'],fmt='o',color=COLORS[a],capsize=3)
        for i,r in enumerate(agg.itertuples()):
            if pd.isna(r.mean):ax.text(.04,i,'NA',transform=ax.get_yaxis_transform(),color='#888',va='center')
        ax.set_title(LABELS[a]+' −\n'+LABELS[b],fontsize=10);ax.set_xlabel('BA difference (pp)');ax.grid(axis='x',alpha=.2)
    counts=metrics[(metrics.task=='position5')&(metrics.method=='Frozen')&(metrics.seed==0)&(metrics.level=='target_session')].set_index('session').n
    axes[0].set_yticks(range(len(sessions)),[f'{s}  n={counts[s]}' for s in sessions]);axes[0].invert_yaxis();fig.suptitle('Position: within-session paired gains, seed mean ± SD; NA = missing class');fig.tight_layout();savefig(fig,report,'position5_session_paired_gains')
    # Confusion matrices are per seed; mean counts visualize repeated fits, not an ensemble.
    cms=pd.read_csv(score/'confusion_matrices.csv')
    for task in c['tasks']:
        k=len(c['tasks'][task]);fig,axes=plt.subplots(2,6,figsize=(17,6.2),layout='constrained')
        for di,date in enumerate(c['target_dates']):
            for mi,method in enumerate(METHODS):
                g=cms[(cms.task==task)&(cms.level=='target_date')&(cms.date==date)&(cms.method==method)]
                cm=g.groupby(['true_label','predicted_label'])['count'].mean().unstack().reindex(index=range(k),columns=range(k)).to_numpy();rat=cm/cm.sum(1,keepdims=True)*100
                ax=axes[di,mi];im=ax.imshow(rat,vmin=0,vmax=100,cmap='Blues');ax.set_xticks(range(k),range(k));ax.set_yticks(range(k),range(k))
                if di==0:ax.set_title(LABELS[method],fontsize=9)
                if mi==0:ax.set_ylabel(date+'\nTrue class')
                if di==1:ax.set_xlabel('Predicted class')
                for i in range(k):
                    for j in range(k):ax.text(j,i,f'{rat[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if rat[i,j]>60 else 'black')
        fig.colorbar(im,ax=axes,label='Row-normalized mean confusion (%)',shrink=.8);savefig(fig,report,task+'_confusion_matrices')
    # All fitted trajectories, explicit CE curves rather than presenting smoke as results.
    for task in c['tasks']:
        fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
        for ax,seed in zip(axes,c['seeds']):
            for stage,color in [('base','#555555'),('g5','#009E73'),('KD_lambda0.1','#D55E00'),('KD_lambda1','#CC79A7')]:
                h=pd.read_csv(out/'training'/task/f'seed{seed}'/stage/'training_log.csv');ax.plot(h.step,h.validation_ce,label=stage,color=color)
            ax.set_title(f'Seed {seed}');ax.set_xlabel('Updates');ax.grid(alpha=.2)
        axes[0].set_ylabel('Source validation CE');axes[-1].legend(fontsize=8);fig.suptitle(task+' — source-only checkpoint selection');fig.tight_layout();savefig(fig,report,task+'_training_curves')
    budget=budget_table(c,out)
    # Core readable tables, also delivered separately for downstream analysis.
    main=[]
    for task in c['tasks']:
        for method in METHODS:
            eq=overall[(overall.task==task)&(overall.method==method)&(overall.level=='target_date_equal')].iloc[0]
            pool=overall[(overall.task==task)&(overall.method==method)&(overall.level=='target_pooled')].iloc[0]
            main.append({'任务':task,'方法':LABELS[method],'两日等权 BA (%)':fmt(eq.balanced_accuracy_mean,eq.balanced_accuracy_std),'合并 Accuracy (%)':fmt(pool.accuracy_mean,pool.accuracy_std),'合并 BA (%)':fmt(pool.balanced_accuracy_mean,pool.balanced_accuracy_std),'合并 Macro-F1 (%)':fmt(pool.macro_f1_mean,pool.macro_f1_std),'测试 n':int(pool.n)})
    mainframe=pd.DataFrame(main);mainframe.to_csv(report/'main_results.csv',index=False)
    def diff(comparison,date,metric='balanced_accuracy'):
        q=pairsum[(pairsum.task=='position5')&(pairsum.level=='target_date')&(pairsum.date==date)&(pairsum.comparison==comparison)].iloc[0]
        return fmt(q[metric+'_mean'],q[metric+'_std'],1)
    frozen=daily[(daily.task=='position5')&(daily.method=='Frozen')].set_index('date');src=frozen.loc[c['source_date']]
    decline=pd.read_csv(score/'Frozen_source_to_target_decline.csv');decl=decline[decline.task=='position5'].groupby('date')[METRICS].agg(['mean','std'])
    answers=[f'1. **Frozen 的源到目标变化：**位置任务源日配对留出 n={int(src.n)}，Accuracy {fmt(src.accuracy_mean,src.accuracy_std)}%，BA {fmt(src.balanced_accuracy_mean,src.balanced_accuracy_std)}%。']
    for date in c['target_dates']:
        r=frozen.loc[date];d=decl.loc[date];answers[0]+=f' {date} Accuracy {fmt(r.accuracy_mean,r.accuracy_std)}%，BA {fmt(r.balanced_accuracy_mean,r.balanced_accuracy_std)}%；源减目标分别 {fmt(d[("accuracy","mean")],d[("accuracy","std")],1)}、{fmt(d[("balanced_accuracy","mean")],d[("balanced_accuracy","std")],1)} pp。'
    answers += ['2. **无标签矩校正的收益：**位置任务 Moments−Frozen 的 BA 在两目标日依次为 '+ '；'.join(date+'：'+diff('Moments - Frozen',date)+' pp' for date in c['target_dates'])+'。正值为恢复，负值为降低。',
                '3. **G5 在相同校正上的额外收益：**G5−Moments 的 BA 依次为 '+'；'.join(date+'：'+diff('G5 - Moments',date)+' pp' for date in c['target_dates'])+'。',
                '4. **代码教师学生的增量：**'+'；'.join(date+'：D−G5 '+diff('KDstudent - G5',date)+'、D−E-step '+diff('KDstudent - E-step',date)+'、D−E-label '+diff('KDstudent - E-label',date)+' pp' for date in c['target_dates'])+'。以下保留全部seed方向和类别贡献；这些种子SD不构成跨日期置信区间，不能据此声称可靠的总体优势。']
    text='# VISEEG sub-87737672 跨 session 三任务分类实验\n\n'+'\n\n'.join(answers)+'\n\n'
    text+='## 本轮执行与配置代号\n\n本轮实际完成源日工程检查、三任务独立训练、匿名盲预测、封存后评分、历史核对及图表生成。相较Indy实现，改为31通道事件trial分类：保留完整150点、最后潜变量读出、无连续窗口burn-in或速度损失。既有Indy及Emotion Video文件保留。\n\n'
    text+='`20261201_sub87737672_g5_teacher`：`20261201` 为本轮登记日期；`sub87737672` 为唯一被试；`g5` 为 fixed_self_mask 统计校正加学习式修正；`teacher` 为源会话代码教师及学生配对对照。完整配置文件为 `configs/viseeg_session_classification/sub87737672_g5_teacher.json`。任务后缀 `position5`/`rotation5`/`brightness4` 分别表示位置5类、旋转5类、亮度4类。`seed0/1/2` 仅改变初始化和预先生成的训练batch计划。\n\n'
    dictionary=pd.DataFrame([['Frozen','A：同任务seed公共GRU与分类头，固定F训练统计'],['Moments','B：与A共享权重，以当前16-trial前缀总体矩校正'],['G5','C：固定α=1，前缀self校正，显式64维矩差mask为零，11维代码'],['KD_lambda0.1 / KD_lambda1','D候选：T=2、KL权重0.1/1；按三seed源validation均值选一个任务级λ'],['KDstudent','D：选定λ与每seed源validation最佳checkpoint的学生'],['E-step','E同一纯监督轨迹：取D所选学生更新步数'],['E-label','E同一轨迹：再加两种教师初始化实际80步/场所消耗的梯度标签曝光']],columns=['代号','设置'])
    text+=md_table(dictionary)+'\n完整训练预算、正则公式、检查节点、并列规则、尺度保护及盲接口见 [PLAN.md](PLAN.md)。\n\n'
    text+='## 三任务主结果\n\n所有百分比均为三个seed均值 ± 样本标准差（ddof=1），不是概率集成。主列先按日期合并trial计算BA，再对两日等权；其他列将所有目标trial合并。两种汇总不可互换。随机均匀水平：位置/旋转20%，亮度25%。\n\n'+md_table(mainframe)+'\n'
    text+='本轮解码整体接近随机水平。位置任务源日Frozen本身未建立明显高于随机的解码能力，源减目标为负不能解读为漂移被克服。位置的最高点估计为Frozen，旋转为E-label，亮度为KDstudent；这些排序不能视为已证实的模型优势。\n\n'
    text+='![位置逐日表现](position5_date_performance.png)\n\n![位置类别召回](position5_class_recall.png)\n\n![逐场配对收益](position5_session_paired_gains.png)\n\n'
    text+='## 数据核对、权限与实际训练量\n\n发布包X为float32 [trial,31,150]，200Hz，原单位V，统一×1e6成µV；刺激后[0,750)ms，末点745ms。沿用质控、原参考和基线校正。仅本被试，共6323trial；源日1710，目标两日4613。校验60个源发布文件的SHA256，UID与source_uuid/onset唯一，数组索引与trial文件核对。被排除的ses-26111704未引入。C01在两任务的原角色和无标签前缀完全一致。\n\n'
    stage=pd.read_csv(out/'source_permissions.csv');stagecounts=stage.groupby(['task','stage']).size().unstack(fill_value=0);text+=md_table(stagecounts.reset_index())+'\n'
    text+='标签均重新映射，未把y.npy的13条件编码直接当任务标签：位置C01/C02/C03/C04/C05→0/1/2/3/4（中心/上/下/左/右）；旋转C01/C06/C07/C08/C09→0/1/2/3/4（0°/+45°/−45°/+90°/−90°）；亮度C10/C11/C12/C13→0/1/2/3（L1/L2/L3/L4）。\n\n'
    text+='F/L/S均来自原train去前缀后的按时序50%/20%/余数分段；原500/560/409训练母集不能充当公共GRU实际训练数。前缀没有梯度监督，L没有梯度，S只用于学生CE/软目标；原validation只选模。所有目标标签仅进入封存后评分。目标后缀按全部条件取16前缀后再按任务评分。\n\n'
    eligibility=pd.read_csv(out/'teacher_eligibility.csv');text+=md_table(eligibility[['task','session','F_n','L_n','S_n','teacher_eligible','reason']])+'\n'
    sessiontable=pd.read_csv(out/'session_order.csv');text+=md_table(sessiontable[['session','date','n','prefix_n','suffix_n','status','recording_status']])+'\n'
    text+='每个非空场16-trial前缀独立估矩及代码，之后固定；0-trial空场保留。短场仍进入当日池化，缺类的逐场BA/Macro-F1为NA。逐类缺失recall为NA；有真实样本但未预测出的类recall为0；零预测分母precision按0，完整类别Macro-F1按全部K类。标准差floor=0.001µV，前缀和三任务F统计的触发均为0。\n\n'
    text+='## 逐日结果与配对差\n\n'
    for task in c['tasks']:
        rows=[]
        for date in dates:
            for method in METHODS:
                r=daily[(daily.task==task)&(daily.date==date)&(daily.method==method)].iloc[0]
                rows.append(dict(日期=date,方法=LABELS[method],n=int(r.n),类别数=r.class_counts,Accuracy=fmt(r.accuracy_mean,r.accuracy_std),BA=fmt(r.balanced_accuracy_mean,r.balanced_accuracy_std),MacroF1=fmt(r.macro_f1_mean,r.macro_f1_std)))
        text+='### '+task+'\n\n'+md_table(pd.DataFrame(rows))+'\n'
        pairedrows=[]
        for date in c['target_dates']:
            for a,b in COMPARISONS:
                g=pairs[(pairs.task==task)&(pairs.level=='target_date')&(pairs.date==date)&(pairs.comparison==a+' - '+b)].sort_values('seed')
                pairedrows.append(dict(日期=date,比较=a+' − '+b,**{f'seed{s} BA pp':f'{g[g.seed==s].balanced_accuracy.iloc[0]:+.2f}' for s in c['seeds']},均值SD=fmt(g.balanced_accuracy.mean(),g.balanced_accuracy.std(ddof=1),1)))
        text+=md_table(pd.DataFrame(pairedrows))+'\n'
    text+='## 类别贡献与逐场异质性\n\n'
    for task in c['tasks']:
        for date in c['target_dates']:
            for compare in ['KDstudent - G5','KDstudent - E-step','KDstudent - E-label']:
                g=contrib[(contrib.task==task)&(contrib.date==date)&(contrib.comparison==compare)].groupby('condition')[['recall_difference_pp','BA_contribution_pp']].mean()
                best=g.BA_contribution_pp.idxmax();worst=g.BA_contribution_pp.idxmin()
                text+=f'- {task} {date}，{compare}：最大正向贡献 {best}，召回差 {g.loc[best,"recall_difference_pp"]:+.2f} pp、BA贡献 {g.loc[best,"BA_contribution_pp"]:+.2f} pp；最小贡献 {worst}，召回差 {g.loc[worst,"recall_difference_pp"]:+.2f} pp、BA贡献 {g.loc[worst,"BA_contribution_pp"]:+.2f} pp。\n'
    text+='\n“最大正向贡献”若仍为负即各类均无正增益；各类贡献=召回差/K，其和等于BA差。完整逐seed类别数据见class_contributions.csv。逐session表包括空场和缺类场，NA不填零，不按稳定性筛选整日评分集合。\n\n'
    sess=pd.read_csv(score/'per_session_summary.csv')
    for task in c['tasks']:
        rows=[]
        for session in sessiontable[~sessiontable.source].session:
            g=sess[(sess.task==task)&(sess.session==session)].set_index('method');r=g.loc['Frozen']
            rows.append(dict(session=session,日期=r.date,n=int(r.n),类别数=r.class_counts,缺类=bool(r.missing_classes),**{method:fmt(g.loc[method,'balanced_accuracy_mean'],g.loc[method,'balanced_accuracy_std']) for method in METHODS}))
        text+='### '+task+' 逐场 BA (%)\n\n'+md_table(pd.DataFrame(rows))+'\n'
    text+='## 选择回执、曝光与计算成本\n\n'
    selections=[]
    for task in c['tasks']:
        ls=read(out/'training'/task/'lambda_selection.json')
        for seed in c['seeds']:
            p=out/'training'/task/f'seed{seed}';match=read(p/'exposure_matching.json')
            selections.append(dict(task=task,seed=seed,lambda_value=ls['selected_lambda'],base_step=read(p/'base/complete.json')['selected_step'],G5_step=read(p/'g5/complete.json')['selected_step'],D_step=match['student_selected_steps'],E_step=match['E_step_steps'],E_label_step=match['E_label_steps'],teacher_executed_steps=match['teacher_actual_steps'],matched_exposure=match['D_retained_gradient_exposures'],difference=match['difference']))
    pd.DataFrame(selections).to_csv(report/'selected_configuration_receipts.csv',index=False);text+=md_table(pd.DataFrame(selections))+'\n'
    zero_bases=[f'{r["task"]}/seed{r["seed"]}' for r in selections if r['base_step']==0]
    text+='源validation选择了第0步公共模型的配置：'+', '.join(zero_bases)+'。这些配置实际执行了600步搜索，但最终保留的是随机初始化底座；第0步是训练前登记的候选，不应称为已经学得良好源日解码器。相应G5和学生仍按规定训练。\n\n'
    totals=budget.groupby('task')[['completed_steps','actual_exposures_including_retries','source_validation_trial_inferences','local_L_trial_inferences','elapsed_seconds']].sum().reset_index();text+=md_table(totals.round(2))+'\n'
    text+=f'正式完成 {len(budget)} 条训练轨迹，实际执行 {int(budget.executed_updates_including_retries.sum()):,} 个梯度更新，合计梯度标签曝光 {int(budget.actual_exposures_including_retries.sum()):,} 次；耗时为各训练阶段实测累计 {budget.elapsed_seconds.sum()/60:.2f} 分钟（不含准备、评分、绘图）。每个seed教师两初始化共480步，标签曝光15360；E-label精确匹配所选D学生CE加全部教师拟码成本，差额0。两个λ候选各完整400步产生的搜索成本在computation_budget.csv单列，不因选择更早checkpoint而抹去。L/validation仅前向计数另列，教师S软推理每task/seed一次，不计梯度标签曝光。每轨迹独立trial数、重复曝光、更新次数和耗时均在预算CSV。\n\n'
    params=budget.groupby(['task','trajectory'])[['total_parameters','trainable_parameters']].first().reset_index();params=params[params.trajectory.isin(['base','g5','KD_lambda0.1','E_supervised'])];text+=md_table(params)+'\n'
    text+='参数量：位置/旋转公共28133，亮度28116；G5总量分别70890/70873，新增修正与生成器42757，其中学生可训练生成器10603，全部修正基冻结。教师每场仅11个可训练系数。共享底座和G5成本单列；曝光匹配不是计算量、超参数搜索或选模机会完全匹配。\n\n'
    text+='## 历史评分核对、工程记录与限制\n\n'+md_table(pd.read_csv(score/'historical_EEGNet_check.csv')[['task','date','scope','n','accuracy','balanced_accuracy']].round(6))+'\n'
    extra=overall[overall.level=='source_original_extra_reference'];etable=[]
    for r in extra.itertuples():etable.append(dict(task=r.task,n=int(r.n),Accuracy=fmt(r.accuracy_mean,r.accuracy_std),BA=fmt(r.balanced_accuracy_mean,r.balanced_accuracy_std)))
    text+='Frozen在原完整同日test的额外参照（不混入源日配对曲线）：\n\n'+md_table(pd.DataFrame(etable))+'\n'
    seal=read(out/'BLIND_SEAL.json');receipt=read(out/'SCORING_RECEIPT.json');zero=pd.read_csv(out/'blind_predictions/zero_code_checks.csv');smoke=read(out/'smoke/audit.json')
    text+=f'三任务盲预测统一封存于 {seal["sealed_at"]}，评分读取真值始于 {receipt["started"]}。盲进程对所有后缀预测三任务，禁止原始/真值访问，目标梯度0，权重前后哈希相同。零码对Moments最大logit误差 {zero.max_logit_error.max():.3g}，预定容差atol=2e-5、rtol=1e-5。历史EEGNet位置原64次Accuracy62.50%，相同目标集合分别约38.58%和47.87%，评分独立复核通过，未作为当前GRU训练目标。\n\n'
    text+=f'开发smoke使用源位置真实EEG，16-trial loss前5步均值{smoke["first5_loss"]:.4f}、末5步{smoke["last5_loss"]:.6f}，不作为测试成绩。初次GPU工程检查因零码审计切eval后未恢复cuDNN训练保留区而失败；正式训练前已修复并通过复测，记录见smoke/development_failure.json。正式轨迹异常和恢复尝试保留在executed_updates.jsonl，正式完成情况以COMPLETION_AUDIT.json为准。\n\n'
    text+='本实验评价发布数据中的刺激位置、旋转及亮度条件分类；没有主观情绪标签。只有一个被试、一个有标签源日与两个目标日；seed不是被试或日期重复。前缀事件锁定EEG可包含刺激组成及录制条件的变化，统计校正或代码收益不能直接解释为特定神经动力学漂移。时间排序F/L/S使教师与学生确实在不同trial上，但两段条件与时间组成仍可能不同；教师只在3个源场合格，其余S仅真实CE。G5及学生采用事前固定的会话平衡循环，极短场的少量F/S会被更多次重复，不能等同每个独立trial等权训练；例如位置源06仅F=1、S=2且全为中心类。这是类别偏置的可能混杂，尚未做因果消融。早期验证最佳点、短场缺类、少量源F及单一源日均限制模型优势的解释。本轮无跨日期置信区间或显著性检验，正向均值不等于可靠总体优势；全部负结果保留。\n\n'
    text+='## 文件与复现\n\n输出目录：`'+str(out)+'`。报告目录：`'+str(report)+'`。训练配置与种子在config.json，冻结方案在PLAN.md/TRAINING_LOCK.json；原角色/前缀/阶段权限在source_permissions.csv、prefix_manifest.csv、excluded_queries.csv；教师资格在teacher_eligibility.csv；每阶段日志、选择回执、checkpoint、配对batch计划在training/。MODEL_LOCK.json及BLIND_SEAL.json记录哈希。scoring/含逐trial logits/概率、全部指标/混淆矩阵/差值/类别贡献、历史核对、计算预算；主要可读表与PNG/PDF图在本报告目录。完整命令见源模块README.md。\n'
    (report/'REPORT.md').write_text(text)
    write(report/'figure_manifest.json',dict(created=now(),figures=[p.name for p in sorted(report.glob('*.png'))],source_metric_sha256=digest(score/'metrics.csv'),seed_SD_not_date_CI=True))
    print('REPORT COMPLETE',report/'REPORT.md',flush=True)
