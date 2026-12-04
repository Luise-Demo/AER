import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .score import M,PAIRS
from src.scripts.viseeg_session_classification.report import md_table
ORDER=['Frozen','Moments','Expanded_EEGNet']+S1+['S2_input_continue_common','S2_input_pointwise_common','S2_input_continue_fixed200','S2_input_pointwise_fixed200','S2_input_continue_independent','S2_input_pointwise_independent','S1_train12_1221_mean_code','S2_input_pointwise_common_mean_code']
SHORT=['Frozen','Moments','Expanded EEGNet','S1 source5','S1 train12','S1 matched454','S1 static12','S2 input common','S2 pointwise common','S2 input 200','S2 pointwise 200','S2 input best','S2 pointwise best','S1 mean code','S2 mean code']
def fmt(m,s,scale=100):return f'{m*scale:.2f}' if pd.isna(s) else f'{m*scale:.2f} ± {s*scale:.2f}'
def figs(fig,name):
 fig.savefig(REPORT/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(REPORT/f'{name}.pdf',bbox_inches='tight');plt.close(fig)
def report():
 folder=OUT/'scoring';summary=pd.read_csv(folder/'summary.csv');df=pd.read_csv(folder/'metrics.csv');pair=pd.read_csv(folder/'paired_summary.csv');rawpair=pd.read_csv(folder/'paired_differences.csv');candidates=pd.read_csv(OUT/'candidate_counts.csv');main=summary[(summary.scope=='final_test')&(summary.session=='pooled')].set_index('method').loc[ORDER]
 table=pd.DataFrame([dict(配置=name,n=int(r.n),Accuracy=fmt(r.accuracy_mean,r.accuracy_std),BA=fmt(r.balanced_accuracy_mean,r.balanced_accuracy_std),MacroF1=fmt(r.macro_f1_mean,r.macro_f1_std)) for name,r in main.iterrows()]);table.to_csv(REPORT/'main_results.csv',index=False)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
 core=ORDER[:9]+ORDER[-2:];colors=plt.cm.tab20(np.linspace(0,.95,len(core)))
 fig,axes=plt.subplots(1,3,figsize=(16,6.2),sharey=True,sharex=True)
 for ax,session in zip(axes,['ses-26111701','ses-26111702','pooled']):
  g=summary[(summary.scope=='final_test')&(summary.session==session)].set_index('method').loc[core];vals=g.balanced_accuracy_mean.to_numpy()*100;sd=g.balanced_accuracy_std.fillna(0).to_numpy()*100;ax.barh(range(len(core)),vals,xerr=sd,color=colors,capsize=3);ax.axvline(20,ls='--',color='#888');ax.set_title(session+f' (n={int(g.n.iloc[0])})');ax.set_xlabel('Balanced accuracy (%)');ax.grid(axis='x',alpha=.2)
 axes[0].set_yticks(range(len(core)),[SHORT[ORDER.index(n)] for n in core]);axes[0].invert_yaxis();fig.suptitle('Final historical test day 2026-11-17 — seed mean ± sample SD; Frozen/Moments single value');fig.tight_layout();figs(fig,'final_methods')
 fig,axes=plt.subplots(1,3,figsize=(15,6),layout='constrained')
 for ax,session in zip(axes,['ses-26111701','ses-26111702','pooled']):
  g=summary[(summary.scope=='final_test')&(summary.session==session)].set_index('method').loc[core];v=g[[f'recall_{i}_mean' for i in range(5)]].to_numpy()*100;im=ax.imshow(v,vmin=0,vmax=100,cmap='viridis',aspect='auto');ax.set_title(session);ax.set_xticks(range(5),['Center','Up','Down','Left','Right']);ax.set_yticks(range(len(core)),[SHORT[ORDER.index(n)] for n in core])
  for i in range(len(core)):
   for j in range(5):ax.text(j,i,f'{v[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if v[i,j]<60 else 'black')
 fig.colorbar(im,ax=axes,label='Recall (%)',shrink=.8);figs(fig,'class_recall')
 fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
 for ax,session in zip(axes,['ses-26111701','ses-26111702','pooled']):
  for j,kind in enumerate(['common','fixed200','independent']):
   comp=f'S2_input_pointwise_{kind} - S2_input_continue_{kind}';g=rawpair[(rawpair.scope=='final_test')&(rawpair.session==session)&(rawpair.comparison==comp)].sort_values('seed');v=g.balanced_accuracy.to_numpy();ax.scatter(j+np.linspace(-.1,.1,3),v,color=['#0072B2','#D55E00','#009E73'],s=30);ax.errorbar(j,np.mean(v),yerr=np.std(v,ddof=1),fmt='ks',capsize=4)
  ax.set_title(session);ax.axhline(0,color='#888',ls='--');ax.set_xticks(range(3),['Common u\n(primary)','Fixed 200','Own best\n(secondary)']);ax.grid(axis='y',alpha=.2)
 from matplotlib.lines import Line2D
 axes[-1].legend(handles=[Line2D([0],[0],marker='o',ls='',color=color,label=f'Seed {seed}') for seed,color in enumerate(['#0072B2','#D55E00','#009E73'])]+[Line2D([0],[0],marker='s',color='black',label='Mean ± sample SD')],fontsize=7,loc='upper right')
 axes[0].set_ylabel('Pointwise − input continuation BA (pp)');fig.tight_layout();figs(fig,'S2_paired_gains')
 # Explicit source, validation and final roles in a separate diagnostic figure.
 fig,ax=plt.subplots(figsize=(9,5))
 for name in ['Frozen','Moments','Expanded_EEGNet','S1_train12_1221','S2_input_pointwise_common']:
  g=summary[(summary.session=='pooled')&(summary.method==name)].set_index('scope').loc[['source_paired','validation','final_test']];ax.errorbar(range(3),g.balanced_accuracy_mean*100,yerr=g.balanced_accuracy_std.fillna(0)*100,label=name,marker='o',capsize=3)
 ax.set_xticks(range(3),['11-08 source diagnosis\nn=60','11-11 validation (selection)\nn=376','11-17 final historical test\nn=516']);ax.set_ylabel('BA (%)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();figs(fig,'roles_diagnostic')
 # Curves and exact selection points.
 fig,axes=plt.subplots(1,3,figsize=(14,4))
 for seed,ax in enumerate(axes):
  for name in S1+S2:
   h=pd.read_csv(OUT/'training'/f'seed{seed}'/name/'history.csv');ax.plot(h.step,h.validation_ce,label=name)
  ax.set_title(f'Adapter seed {seed}');ax.set_xlabel('Stage update');ax.set_ylabel('Validation CE');ax.grid(alpha=.2)
 axes[-1].legend(fontsize=6);fig.tight_layout();figs(fig,'selection_curves')
 # Exposure and selected model parameter audit.
 budget=[];selection=[]
 historical=set(pd.read_csv(OUT/'source/permissions.csv').query('date == "2026-11-08" and role == "train" and label == label').trial_uid)
 prefix=pd.read_csv(OUT/'prefix_manifest.csv');corrected=prefix.copy();corrected['original_all_condition_train']=prefix.historical_base_supervised;corrected['historical_base_supervised']=corrected.trial_uid.isin(historical);corrected.to_csv(OUT/'prefix_permissions_corrected.csv',index=False)
 assert corrected.historical_base_supervised.sum()==46
 write(OUT/'METADATA_CORRECTION.json',dict(corrected_at=now(),field='historical_base_supervised',original_true=80,corrected_true=46,reason='Original audit flag denoted source original train across all 13 conditions; position historical base trained only C01-C05.',authoritative_file='prefix_permissions_corrected.csv',training_predictions_and_selection_affected=False,locked_original_preserved=True))
 source=pd.read_csv(OUT/'source/permissions.csv').set_index('index')
 for seed in range(3):
  root=OUT/'training'/f'seed{seed}'
  for path in root.glob('*/complete.json'):
   r=read(path);name=path.parent.name
   if name=='Expanded_EEGNet':selected_ids=np.load(path.parent/'epoch_plans.npy')[:r['selected_epoch']].flatten();executed_ids=np.load(path.parent/'epoch_plans.npy').flatten();selected_step=r['selected_epoch']*20;steps=2000
   else:
    batch=np.load(path.parent/'batches.npy');selected_ids=batch[:r['selected_step']].flatten();executed_ids=batch.flatten();selected_step=r['selected_step'];steps=r['steps']
   actual=set(executed_ids);chosen=set(selected_ids);old=sum(source.loc[list(chosen)].trial_uid.isin(historical)) if chosen else 0
   budget.append(dict(seed=seed,configuration=name,steps=steps,actual_label_exposures=len(executed_ids),actual_unique_UIDs=len(actual),selected_step=selected_step,selected_label_exposures=len(selected_ids),selected_unique_UIDs=len(chosen),selected_historically_seen_UIDs=old,selected_new_label_UIDs=len(chosen)-old,seconds=r['seconds'],parameters=r['total_parameters'],trainable_parameters=r['trainable_parameters']))
  parent=read(root/'S1_train12_1221/complete.json')['selected_step'];h=pd.read_csv(root/'common_step_selection.csv');u=int(h.sort_values(['mean_ce','step']).iloc[0].step);selection.append(dict(seed=seed,S1_parent_step=parent,common_u=u,input_independent=read(root/'S2_input_continue/complete.json')['selected_step'],pointwise_independent=read(root/'S2_input_pointwise/complete.json')['selected_step'],both_executed=200))
 budget=pd.DataFrame(budget);budget.to_csv(folder/'exposure_and_parameters.csv',index=False);pd.DataFrame(selection).to_csv(folder/'S2_selection.csv',index=False)
 def delta(a,b,session='pooled'):
  r=pair[(pair.comparison==a+' - '+b)&(pair.scope=='final_test')&(pair.session==session)].iloc[0];return fmt(r.balanced_accuracy_mean,r.balanced_accuracy_std,1)
 text='# sub-87737672 EEGNet 跨 session 位置五分类\n\n'
 text+=f'1. **扩展监督普通EEGNet相对历史Frozen：**最终516次合并BA差 {delta("Expanded_EEGNet","Frozen")} pp。新增标签之外，初始化、100epoch训练和验证集也发生变化，不能解释为新增标签的单独因果效应。\n\n'
 text+=f'2. **输入AER是否有净收益：**S1_train12_1221减Frozen为 {delta("S1_train12_1221","Frozen")} pp，减Moments为 {delta("S1_train12_1221","Moments")} pp，减共享静态码为 {delta("S1_train12_1221","S1_static12_1221")} pp。\n\n'
 text+=f'3. **5场到12场：**全1221池减source5为 {delta("S1_train12_1221","S1_source5_454")} pp；固定454池减source5为 {delta("S1_train12_454matched","S1_source5_454")} pp。等量只限本轮AER候选池；matched池历史已见177、新增277，与历史500并集777。\n\n'
 text+=f'4. **卷积修正主比较：**共同u下pointwise−input为 {delta("S2_input_pointwise_common","S2_input_continue_common")} pp；固定200步为 {delta("S2_input_pointwise_fixed200","S2_input_continue_fixed200")} pp；独立最佳次要比较为 {delta("S2_input_pointwise_independent","S2_input_continue_independent")} pp。\n\n'
 text+=f'5. **均码替换：**S1均码减本场码为 {delta("S1_train12_1221_mean_code","S1_train12_1221")} pp；S2共同u卷积模型对应差为 {delta("S2_input_pointwise_common_mean_code","S2_input_pointwise_common")} pp。接收场Moments保持不变；按checkpoint、seed分别计算训练12场等权均码，无跨seed混合。\n\n'
 text+='## 本轮配置和执行\n\n配置position5_primary使用primary_role。运行代号`20261203_sub87737672_eegnet_aer`：20261203为登记日，sub87737672为被试，eegnet为历史EEGNet-8,2，aer为输入/卷积修正。独立新代码目录src/scripts/viseeg_eegnet_aer，历史规格、数据、模型、GRU运行未修改。\n\n'
 dictionary=[['Frozen / Moments','固定历史seed42；源训练矩 / 当前前缀矩，确定性只计一次'],['Expanded_EEGNet','从头训练1267个UID，seed0/1/2，100epoch'],['S1_source5_454','阶段一：5个源场、454候选查询'],['S1_train12_1221','阶段一：12个源场、1221查询；阶段二父模型'],['S1_train12_454matched','12场固定454查询、五类匹配；抽样seed20261202'],['S1_static12_1221','12场1221，同batch同预算，学习共享静态11维码'],['S2_input_continue','阶段二：继承最优S1权重及对应AdamW状态，输入续训'],['S2_input_pointwise','同起点另加block3[1]秩≤2残差，输入适配也继续更新'],['common / fixed200 / independent','共同CE最优续训步数 / 固定200 / 各自独立最佳'],['mean_code','同seed、同checkpoint的12训练场码等权平均后重新预测']]
 text+=md_table(pd.DataFrame(dictionary,columns=['完整代号/后缀','含义']))+'\n'
 text+='## 主结果：最终11-17整日516次合并\n\n均值±样本SD(ddof=1)，单位%；固定Frozen/Moments仅单值、SD不适用。适配器seed波动不代表底座训练或跨日期不确定性。BA是全部5类recall均值，不先平均概率。\n\n'+md_table(table)+'\n'
 text+='![两场和整日](final_methods.png)\n\n![类别召回](class_recall.png)\n\n![阶段二配对增益](S2_paired_gains.png)\n\n'
 text+='## 数据和权限\n\n只用发布31通道float32 V、200Hz、[0,750)ms EEG。原预处理与基线校正不重复。原500/62/64身份保留；前缀按全刺激条件在任务筛选之前选定，源11-08限定原train。4空场及短场保留，不重选前缀。AER原5场454类数99/91/90/88/86，新增7场767，验证2场376，最终2场516。原validation/test不参与新增选择。历史500训练中46个位置前缀已被底座监督；Expanded按规格仍使用历史全部500，这不改变当前AER前缀标签禁用规则。\n\n'
 text+=md_table(candidates)+'\n'
 text+='匹配抽样先每场随机1次，再按类别补足配额，无放回、固定seed、未重抽。12场matched池含277个新标签，而5场454均为历史已见，且新增日期组成不同，不能把差值完全归因为上下文数量。每个池按trial等权循环；同batch分场，CE与正则按该场trial数/batch数加权。\n\n'
 text+='交付元数据更正：锁定的prefix_manifest中historical_base_supervised字段原先把源全13条件train前缀80次都标为已监督；位置底座实际只见过其中46次C01–C05。正确逐UID标记见prefix_permissions_corrected.csv，其余34次为False。原锁定文件保留，错误字段未被训练、采样、前缀选择或预测使用；本更正不改变任何模型或分数。\n\n'
 text+='## 各场、等权与数据角色\n\n'
 for scope in ['source_paired','validation','final_test']:
  sub=summary[(summary.scope==scope)&(summary.method.isin(core))&(summary.session.isin(['pooled','session_equal','ses-26111701','ses-26111702']))];t=[]
  for r in sub.itertuples():t.append(dict(角色=scope,session=r.session,配置=r.method,n=r.n,Accuracy=fmt(r.accuracy_mean,r.accuracy_std),BA=fmt(r.balanced_accuracy_mean,r.balanced_accuracy_std),MacroF1=fmt(r.macro_f1_mean,r.macro_f1_std)))
  text+=md_table(pd.DataFrame(t))+'\n'
 text+='![源诊断、选模和最终测试](roles_diagnostic.png)\n\n源诊断60次、验证376次与最终516次不是相同分布或相同用途；验证成绩不是独立测试结果。两场等权与516次合并分别提供，不混称。\n\n'
 text+='## 严格配对与类别贡献\n\n'+md_table(pd.DataFrame(selection))+'\n所有两分支均执行200步。共同u=0为合法选择，此时新增卷积残差仍为零；应解释为验证集未选择继续更新，不能称卷积结构有效改善。\n\n'
 for a,b in PAIRS:
  g=rawpair[(rawpair.scope=='final_test')&(rawpair.comparison==a+' - '+b)&rawpair.session.isin(['pooled','ses-26111701','ses-26111702'])];t=[]
  for (session,seed),r in g.groupby(['session','seed']):
   r=r.iloc[0];t.append(dict(比较=a+' − '+b,session=session,seed=seed,BA_pp=round(r.balanced_accuracy,3),**{f'{name}召回差pp':round(r[f'recall_{i}'],3) for i,name in enumerate(['中心','上','下','左','右'])}))
  text+=md_table(pd.DataFrame(t))+'\n'
 text+='各类对BA的贡献等于该类recall差/5，可能彼此抵消。上述逐seed、两场方向全部保留。均码仅替换生成码，保留接收Moments；静态与条件生成器参数量不同，单独静态对照不完全隔离上下文信息作用。\n\n'
 # Explicit retained gains versus Moments for mean-code ablations.
 text+='均码保留的BA收益（相对固定Moments，单位pp）：\n\n'
 retained=[]
 for name in ['S1_train12_1221','S1_train12_1221_mean_code','S2_input_pointwise_common','S2_input_pointwise_common_mean_code']:
  r=main.loc[name];baseline=main.loc['Moments','balanced_accuracy_mean'];retained.append(dict(配置=name,BA=fmt(r.balanced_accuracy_mean,r.balanced_accuracy_std),相对Moments_pp=fmt(r.balanced_accuracy_mean-baseline,r.balanced_accuracy_std,100)))
 text+=md_table(pd.DataFrame(retained))+'\n'
 text+='## 曝光、参数、优化器和训练曲线\n\n'+md_table(budget.round(3))+'\n'
 text+='候选池数量、实际训练曝光、所选checkpoint前的唯一UID及曝光分开记录。S2表中selected_*只统计续训段；其父S1路径需另加，父步数见上表。S2主比较共同u的完整曝光见selection_exposures.csv。expanded每epoch1267次，其他每步32次；静态与全池条件模型batch数组逐项一致。初始化基/生成器/batch/新增卷积RNG独立；S2 step0优化器与所选S1同一时刻精确核验，没有混用400步状态。\n\n'
 text+='![训练选模曲线](selection_curves.png)\n\n正则公式、固定预算与所有规格见PLAN.md及specification快照。归一化只执行一次、std保护1e-12V；冻结历史底座和BN贯穿全部适配checkpoint核验，AER不调用max-norm。仅普通Expanded训练使用原BN/Dropout/max-norm。\n\n'
 receipt=read(OUT/'SCORING_RECEIPT.json');sm=read(OUT/'smoke/audit.json');zeros=pd.read_csv(OUT/'blind_predictions/zero_checks.csv')
 text+=f'## 盲预测、核验与解释边界\n\n源日64次逐trial概率最大复现误差{sm["max_historical_probability_error"]:.3g}，Accuracy62.50%。零码/分叉smoke logits误差均为0，新增Pw梯度范数{sm["pointwise_P_gradient_norm"]:.5g}。正式盲零码最大误差{zeros.max_zero_logit_error.max():.3g}。所有方法先对两场全部后缀预测，封存时间{receipt["sealed_at"]}，最终条件评分开始{receipt["started"]}。按UID关联后历史Frozen Accuracy={receipt["historical_final_accuracy"]*100:.4f}%，BA={receipt["historical_final_BA"]*100:.4f}%，与独立历史预测核对通过。目标更新0，后缀不更新校准、码、BN或参数。\n\n'
 text+='这是单被试、单个已公开历史最终测试日的回顾性比较。初始化和训练seed不是日期或被试重复；没有跨日期置信区间或机制因果检验。事件锁定前缀可反映刺激组成及录制条件，不能单独确认生理漂移。普通模型使用新初始化和新验证集，扩大来源同时改变日期/标签覆盖；负结果全部保留，不以测试修改候选、checkpoint、seed或抽样。smoke不计正式测试成绩。正式21条训练轨迹、盲预测、评分、绘图均完成，最终独立核验见COMPLETION_AUDIT.json；未完成项：无。\n\n'
 text+=f'输出：`{OUT}`。代码与命令见项目src/scripts/viseeg_eegnet_aer/README.md。scoring/含逐trial logits/概率、各层级指标、混淆矩阵、配对差、曝光参数表。training/含全部验证节点模型及对应优化器、batch计划、完整执行日志和选择回执。规格、划分与实现哈希见TRAINING_LOCK.json，预测封存见BLIND_SEAL.json。\n'
 (REPORT/'REPORT.md').write_text(text)
 # Cost until each selected deployment checkpoint, including S1 inherited prefix for S2.
 exposure=[]
 for item in read(OUT/'MODEL_LOCK.json')['models']:
  root=OUT/'training'/f'seed{item["seed"]}';ck=load_checkpoint(OUT/item['path']);name=item['method']
  if name=='Expanded_EEGNet':ids=np.load(root/'Expanded_EEGNet/epoch_plans.npy')[:ck['epoch']].flatten()
  elif name.startswith('S2'):
   parent=read(root/'S1_train12_1221/complete.json')['selected_step'];ids=np.load(root/'full_continuation_plan.npy')[:parent+ck['step']].flatten()
  else:
   foldername='S1_train12_1221' if name.endswith('mean_code') else name;ids=np.load(root/foldername/'batches.npy')[:ck['step']].flatten()
  exposure.append(dict(method=name,seed=item['seed'],selected_checkpoint_step=ck.get('step',ck.get('epoch')),actual_gradient_exposures_on_retained_path=len(ids),unique_UIDs_on_retained_path=len(set(ids))))
 pd.DataFrame(exposure).to_csv(folder/'selection_exposures.csv',index=False)
 print('REPORT',REPORT/'REPORT.md',flush=True)
