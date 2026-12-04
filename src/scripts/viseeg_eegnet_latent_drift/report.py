"""Generate the Chinese report from the sealed exports and computed tables."""
from .common import *
from .plots import GR,GL

def table(df):
 def f(x):
  if pd.isna(x):return 'NA'
  if isinstance(x,(float,np.floating)):return f'{x:.3f}'
  return str(x).replace('|','/')
 return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(f(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))

def write_report():
 m=metadata();g=pd.read_csv(OUT/'group_metrics.csv');cg=pd.read_csv(OUT/'class_geometry.csv');f=g[g.model.eq('Frozen')].set_index('group');h=pd.read_csv(OUT/'split_half_reference.csv');p=pd.read_csv(OUT/'paired_transition_summary.csv');pa=pd.read_csv(OUT/'pca_audit.csv');archive=pd.read_csv(OUT/'archive_reproduction.csv')
 def image(name,caption):return f'\n![{caption}](figures/{name}.png)\n\n{caption}。同名 PDF 为可放大版本。\n'
 main=f.loc[['source_holdout','date_1111','ses-26111701','ses-26111702','date_1117'],['n','accuracy','balanced_accuracy','mean_standardized_drift','common_energy_fraction','mean_residual_drift','mean_scatter_ratio']].reset_index();main.columns=['分组','n','Accuracy %','BA %','平均位移/源散布','共同平移能量 %','平均残差/源散布','平均散布比'];main[['Accuracy %','BA %','共同平移能量 %']]*=100
 future=cg[cg.model.eq('Frozen')&cg.group.isin(['ses-26111701','ses-26111702'])][['group','position','n','n_blocks','standardized_drift','residual_drift','scatter_ratio','recall','mean_margin']].copy();future.recall*=100;future.columns=['场次','位置','n','块数','位移/源散布','残差/源散布','散布比','召回 %','平均余量']
 half=h[h.group.isin(['ses-26111701','ses-26111702'])][['group','label','n_half','within_q95','cross_matched_median','cross_fraction_above_within95','exceeds_within95']].copy();half.label=half.label.map(dict(enumerate(CN)));half.columns=['场次','位置','每半n','同场距离95分位','匹配跨源距离中位数','跨源超过阈值比例','中位数是否超过']
 trans=p[(p.session.str.startswith('ses-261117'))&(p.before=='Frozen')][['session','label','n','correct_before','correct_after','correct_to_wrong','wrong_to_correct','stay_correct','stay_wrong']].copy();trans.label=trans.label.map(dict(enumerate(CN)));trans.columns=['场次','位置','n','Frozen对','Moments对','对→错','错→对','保持对','保持错']
 exp=g[g.model.str.startswith('Expanded')&g.group.isin(['added_train_767','validation_376','ses-26111701','ses-26111702','date_1117'])][['model','group','n','balanced_accuracy','mean_standardized_drift','mean_residual_drift','mean_scatter_ratio']].copy();exp.balanced_accuracy*=100;exp.columns=['模型','分组','n','BA %','平均位移/自身源散布','平均残差/自身源散布','平均散布比']
 sam=pd.read_csv(OUT/'seed_summary.csv');sam=sam[sam.group.isin(['ses-26111701','ses-26111702','date_1117'])].copy();srows=[]
 for r in sam.itertuples():srows.append({'模型':r.model_family,'分组':r.group,'BA %（均值±样本SD）':f'{100*r.balanced_accuracy_mean:.2f} ± {100*r.balanced_accuracy_sample_sd:.2f}','平均标准化位移（均值±SD）':f'{r.mean_standardized_drift_mean:.3f} ± {r.mean_standardized_drift_sample_sd:.3f}'})
 sessions=pd.read_csv(OUT/'per_session_metrics.csv');sess=sessions[sessions.model.eq('Frozen')][['date','session','n','missing_classes','accuracy','balanced_accuracy','recall_0','recall_1','recall_2','recall_3','recall_4']].copy();sess.iloc[:,4:]*=100;sess.columns=['日期','场次','展示n','缺类','Acc %','BA %','中心召回 %','上召回 %','下召回 %','左召回 %','右召回 %']
 surpass=h[(h.exceeds_within95==True)&h.group.str.startswith('ses-261111')][['group','label','cross_median_over_within95']].copy();surpass.label=surpass.label.map(dict(enumerate(CN)));surpass.columns=['11-11场次','位置','匹配跨源中位数/同场95分位']
 intervals=pd.read_csv(OUT/'model_comparison_block_intervals.csv');ivs=intervals[intervals.model.str.startswith('Expanded')&intervals.group.eq('date_1117')].copy();ivs=ivs[['model','measure','difference','ci95_low','ci95_high']];ivs.columns=['模型','量（BA为0–1）','差值vsFrozen','条件95%下界','条件95%上界']
 text=f'''# VISEEG sub-87737672：EEGNet 分类头64维表征的跨日期/跨场变化

完成日期：2026-12-03（北京时间）。这是已有权重的回顾性推理与分析，未训练新模型、未重新选 checkpoint。对象是31通道质控版同一被试的位置五分类，输入为刺激后 [0,750) ms、31×150、200 Hz、单位 V；不是 Emotion Video 视频情绪实验。

## 本轮做了什么与配置代号

新增完整运行代号 **`{C['run_id']}`**：`20261203` 是分析日期，`sub87737672` 是被试，`head64` 表示最终 `Linear(64,5)` 实际收到的64维输入，`drift` 表示当前观测场次间的特征分布变化。统一配置文件 `configs/viseeg_eegnet_latent_drift/head64.json`。主要改动是增加特征 hook、共同源 PCA、配对分数分解和采样/呈现模式对照；历史数据、模型和预测保持原样。

沿用配置：`Frozen` 是只用11-08训练的历史 EEGNet-8,2、seed42；`Moments` 用本场归档全条件16试次无标签前缀的通道均值/标准差。`S1_train12_1221` 中 S1=第一阶段，train12=5个历史来源场+7个新增训练场，1221=454个合格历史查询+767个新增查询；使用原 G5 α=1、各域自身归一化、参考/目标前缀条件码、通道增益/偏置与低秩输入混合。导出名 `S1_seed0/1/2` 指其三个归档 seed，主图固定0。

`Expanded_EEGNet`/`Expanded_seed0/1/2` 是普通 EEGNet 重新训练的旧结果，使用历史500+新增767=1267个有标签试次，376个11-11试次选模。没有把 Expanded 当成无标签适配。S2共同续训选择为0步；审计核对其 S1共有参数完全相同、额外卷积残差为零，因此不另重复分析。

## 直接回答研究问题

1. **变化最明显的是11-17第二场的散布与大幅值试次影响，而不是五类等量、刚性的整体搬移。** 第一场 BA 54.48%，第二场39.45%（按未四舍五入值计算差15.02个百分点）；第二场五类平均标准化中心位移1.654，第一场0.370。第二场共同平移占位移平方和68.28%，去共同平移后仍有平均0.929个源散布的残差；五类散布比6.45–10.28，存在明显的类内扩大与相对构型变化。
2. **哪些变化超出同场波动，必须按类回答。** 两个最终场的中心、右类，匹配样本量跨源距离的中位数超过同块分半95分位；上、下、左没有超过。超越幅度仅约1.09–1.20倍，属于描述性证据，不能宣布多重比较后的显著漂移。第二场中心的单样本块无法分半，尤其限制了该结论。
3. **Moments 使第二场中心类更多跨向“右”分类边界。** 50个中心中，13个由对变错（11→右、1→上、1→下），1个错→对，4个保持对、32个保持错；正确数17→5，召回34%→10%。最终误为右29个。固定“中心−右”平均分数差从+0.0188变为−0.8588，变化−0.8776 logit；该变化由共享头 `(w中心−w右)·Δz` 精确解释。S1三个seed仅判对4/5/6个，未恢复Frozen的中心召回。
4. **扩展训练的 BA 改善伴随更小的平均标准化位移，但不是严格单调关系。** 每个seed在两场均比Frozen提高BA且降低平均位移；最终日合并 BA 53.51%±0.86个百分点，Frozen48.08%，平均提高5.43个百分点。第二场seed2位移最小，却不是BA最高；seed0的去共同平移残差反而增加。不能将准确率提升归因于单一“漂移被消除”。

## 数据范围、提取和复现审计

源参考完整500个训练 UID，包括后来被列入上下文的46个既有受监督位置试次；不因本轮前缀定义而删去。展示集为同日原测试后缀60 + 11-11全部1143 + 11-17第一场294 + 第二场222 = **1719个唯一试次**。额外导出原测试64中未展示4个，仅作62.50%原普通准确率复核，故每个推理条件导出2223个特征。500参考与1719展示互斥。11-11 的767新增训练和376选模验证在 Expanded 图中始终分开；这1143对Frozen是后续日，对Expanded不是独立测试集。

前缀与查询按归档UID及真实onset划分：每场前缀沿用全条件16允许试次；11-08只能来自原训练池，后缀必须晚于该场前缀末次，再筛C01–C05。未读取目标条件列来拟合变换或选模型；先提取并写 FEATURE_SEAL，再关联标签评分。本研究已知历史测试表现，因此仅称本轮导出不使用目标标签，不称新的前瞻盲试验。

`eval()`、`inference_mode()` 冻结BatchNorm；在实际最终Linear注册 `forward_pre_hook`，同时导出末卷积 `[B,16,1,4]`，核对原顺序展平与z逐元素完全相同，未将上下文特征或11维适配码误当分类特征。网络内头重算logits最大误差0；独立NumPy核验见COMPLETION_AUDIT。8条件归档覆盖UID预测类别全部一致，最大概率误差 **{archive.max_probability_error.max():.3g}**（容差atol=rtol=2e-5）。Frozen复核1723条，其余各952条；新导出的11-11训练部分未伪称有归档逐条对照。

{table(archive)}

GPU已有任务占用，本轮以mtenv/CPU两线程完成推理与统计，未中断其他任务。环境版本另存environment.json。未发现UID缺漏、非有限表征或模型状态改变。短场单样本散布输出NA；分析日志的空切片警告来自这些NA格，不是训练失败。

## Frozen主结果：几何变化与分类一起看

这里位移=‖μsc−μ0c‖/r0c；r为类样本协方差迹的平方根，使用ddof=1。共同平移g对五类等权，能量占比=5‖g‖²/Σc‖δc‖²；剩余位移=‖δc−g‖/r0c。均值列对五类等权。余量=真实类logit−最高错误类logit。五类缺失时BA及共同平移量为NA，类别有1个样本时散布NA；缺类召回NA，零预测precision按旧流程记0。整日指标直接合并试次，不平均session分数。

{table(main)}

Frozen在11-11合并BA38.56%，并没有随日期单调恶化；11-17第一场恢复到54.48%，第二场又为39.45%。11-11较稳定样本量的场中，session11 BA35.01%较弱；session02为63.56%，但仅45次。1次/2次短场与小规模同日留出不作为强结论。

{image('frozen_roles_zoom','同源PCA按评估角色分面、按位置着色；源范围放大图，标题列出视野外点数')}

PCA只用Frozen源500拟合：PC1={pa.iloc[0].pc1*100:.2f}%，PC2={pa.iloc[0].pc2*100:.2f}%，合计41.52%源方差。二维投影未覆盖剩余58.48%，不能从二维重叠断言64维无差异。每幅图统一坐标范围；全范围图保存所有极端点，放大图使用源坐标最大绝对值×1.4界限，没有删除数据。类颜色固定中心紫、上蓝、下橙、左绿、右红；跨场图改用组色并给独立图例。

{image('frozen_by_class_zoom','同一位置跨场的类中心方向与散布；星为源类中心，箭头是源到组均值，椭圆为协方差散布轮廓，不是均值CI')}

{image('frozen_by_class_sessions_zoom','按位置分面并区分全部15个展示场；源日灰、11-11蓝、11-17橙，不同深浅标识具体session')}

{image('frozen_geometry_decoding_heatmap','逐session×位置的64维位移、残差、散布、尺度化余量和召回；每格标样本数')}

{table(future)}

第二场“下”召回最低，为8/44=18.18%；“右”26/43=60.47%，其大散布并未对应最差召回。第二场“左”平均余量为正但召回仅38.10%，提示均值可能被少量大正logit影响；完整中位数/IQR见margin_robust_summary.csv。不能仅看平均余量判断多数试次是否正确。

{image('translation_and_interclass','共同平移能量与10对类中心距离相对源的变化；后者不受共同平移影响')}

逐场逐类n≥10的42格中，Frozen位移与召回的描述性Spearmanρ=−0.585，位移与尺度化余量ρ=−0.703；散布比与召回ρ=−0.161。格之间共享场和类别，并非42个独立重复；不报告独立样本p值、不由相关推因果。坐标轴PCA方向不是生理空间方向。

## 同场分半、极端试次与不确定性

使用1000次重复分半（seed20261204）：每个类×采集块内随机分成等量两半；奇数块每次随机剩1个，单样本块无法进入两半。跨源比较从该源类无放回取同样n，与目标半均值比较。主表完整统计始终保留全部试次。对照只估计同一块组成下的取样波动，不包含不同物理块、不同日期的全部差异。

{image('split_half_reference','两个最终场各类的匹配分半波动；菱形超过蓝条仅为描述性阈值比较')}

{table(half)}

第二场中心的完整位移1.617，匹配跨源中位数仅0.623，同场95分位0.558。其原因需结合数据组成：该类最大贡献试次 `60ba4e31fed24434ba930422bba5f58f/trial736` 位于 `ses-26111702/3/4`，该块本类仅1个，无法进入块内分半。该试次贡献中心类散布平方和96.1%；仅作影响诊断时去掉它，类中心位移由1.617变0.559。**主分析没有去掉它**。其输入RMS约209.5µV、绝对峰值约1291.4µV。第二场五类的最大散布贡献试次均来自该segment3/block4，见extreme_trial_influence_diagnostic.csv；可能涉及录制/任务块或残余伪迹，现有证据不能断定原因。此处是导出后追加的透明影响诊断，不用于调参或筛选正式结果。

因此，对第二场不能概括为“五类均稳定超出自然波动”。中心和右类在可分半样本上仅温和超出上述阈值；上/下/左的高变异使其匹配跨源中位数落在此参照内。源同日留出能够分半的中心/下/左也未超过阈值，上/右因每半样本太少不报。11-11超过描述阈值的格如下，其余满足分半条件的格不超过；完整不足样本标记在CSV中。

{table(surpass)}

条件95%区间以 `session/segment_index/block` 整块为抽样单位，在每个已观测session内有放回抽相同块数，重复1000次、seed20261203；源中心和尺度固定，各方法共享同一计划。只有每类≥4个可用块且≥90%重抽有效时给区间；这只是最低可用性门槛，并不证明块独立。最终场中心各6块、其余各4块，推断仍弱。例如第二场中心位移CI约[0.548,7.372]，散布比[1.144,22.105]，很宽。Frozen→Moments中心召回差−24个百分点的配对条件区间约[−28.07,−19.44]个百分点，只条件于这些已观测块与日期。独立日期很少，不能当作跨日期/跨被试区间。

## 呈现模式是否解释了变化

M=混合呈现，S=按任务分段呈现。最终第一场M144/S150，第二场M147/S75；中心M/S分别28/30与30/20。为每个类用源500的M/S比例作两场统一权重，每个类两种模式都有共同支持，保留原64维源尺度。实际与有效n、源权重见mode_control_metrics/weights.csv。

{image('mode_composition_control','固定类×模式的共同权重后，两场的中心距离变化')}

控制后两场间的标准化类中心距离：中心1.536→1.809、上1.672→2.277、下1.491→2.077、左1.887→2.651、右1.470→1.842，均增加约17.8%–40.5%。**当前比例控制没有解释掉差异**；第二场S比例较低，而高影响试次集中S块，重新加权反而放大这部分。不能把这个观察当作模式的因果效应；模式内块组成和条件仍不同。

另做all_comparable共同支持分析：纳入n≥20且五类完整的展示场以及日期/源合并组。受小场模式覆盖限制，中心类没有跨全部组的共同支持，其余四类仅M可支持；因此这项全场控制不提供完整五类BA，也不将缺失中心伪补。不同session中相同block编号不能匹配为同一物理块；块组成明细、块内分半及整块bootstrap共同记录这一限制。

## 输入适配怎样改变误判

Frozen、Moments与S1共享最终W/b，全部用Frozen源PCA与源类尺度。每个配对UID计算动态最高错误类余量；另外固定竞争类j后核对 `(w真实−wj)·(z后−z前)` 与对应logit差的变化。动态最高错误类可能换类，不能把两种差值混称。

{image('center50_predictions_margins','第二场全部50个真实中心：逐次预测、动态余量、固定中心对右分数差、对错转移；图号与完整UID映射另存CSV')}

Moments后中心预测分布为[中心5,上8,下3,左5,右29]；50次平均动态余量−0.596→−1.370（−0.774），固定“中心−右”均值+0.0188→−0.8588。若固定每次Moments的最高错误竞争类，平均分数差变化是−1.031；这些是不同定义，分别留表。共同分类头允许把这一改变精确归到分类头收到的z变化，不能进一步归为某一神经机制。

{image('center50_paired_pca','同50个UID的Frozen→Moments及Moments→S1 seed0箭头，颜色为后者预测类别，全部使用共同Frozen PCA')}

{table(trans)}

第一场中心25/58→26/58，4对→错、5错→对，与第二场方向不同。两场其他四类也各不相同；图中同时保留其转移作为参照。S1从Moments的第二场中心5个正确变为seed0/1/2的4/5/6个，平均余量可改善而正确数未恢复。S1合并最终日BA42.90%±1.37个百分点，低于Frozen48.08%。对11-11新增767也保存配对值，但标记为训练范围探索，正式配对范围是源留出60/验证376/最终516。

{image('paired_all_classes_reference','第一场中心以及两场其他四类的配对转移参照；柱上数字为前后正确数')}

## Expanded_EEGNet：在各自源尺度上的对照

每个seed的PCA均只拟合该模型对同一源500 UID的表征；源均值、类中心、散布和余量SD均使用自身模型。其64维坐标与Frozen没有一一对应，禁止比较两个PCA图的绝对方向/坐标。归一化训练统计沿用各归档checkpoint。主图固定seed0，未按最终表现挑seed。

{image('expanded_roles_zoom','Expanded seed0的自身源PCA；11-11新增训练767与选模376分开，11-17两场为训练留出日期')}

{table(exp)}

{table(pd.DataFrame(srows))}

{image('expanded_accuracy_vs_drift','Frozen与Expanded三个seed在同一批最终UID的BA与平均标准化位移')}

第一场Expanded平均BA61.06%±2.68个百分点，位移0.298±0.005；第二场BA43.29%±1.83个百分点，位移1.203±0.316。作为参照Frozen分别BA54.48%/39.45%，位移0.370/1.654。第二场seed2位移0.840且BA41.24%，seed1位移1.419但BA44.76%，不支持seed间单调规律。seed0第二场残差1.034高于Frozen0.929，虽然总位移下降；“相对类别构型全部修复”的说法不成立。

下表为最终日Expanded−Frozen的配对块条件区间，BA差的单位为0–1（乘100为百分点）。仅描述当前被试/场次，三个seed标准差代表训练随机性，不能代替日期不确定性；源参考拟合不确定性未包含在区间内。各模型自身尺度也使标准化效应并非绝对可比的神经量。

{table(ivs)}

## 联合t-SNE与敏感性

Frozen的1719×64无标签表征联合一次嵌入；同一坐标分别按位置和session着色。主图perplexity30、seed42、PCA初始化、auto学习率、1500迭代；附图p15/p50与p30 seed7。trustworthiness(k=15)约0.893–0.898，仅是邻域投影保真诊断，不是模型性能。

{image('tsne_p30_s42','主联合t-SNE：左按位置、右按场次；两幅点坐标完全相同，不从簇间空隙或方向推断漂移大小')}

{table(pd.read_csv(OUT/'tsne_audit.csv'))}

## 完整逐场性能（Frozen）与交付

{table(sess)}

表中n为本分析展示数，空场为0；ses-26110806有历史训练点但没有同日留出展示点，不是原数据空场。真正空场、短场与缺类由session_inventory.csv区分。完整逐日期各类召回及所有seed指标在per_date_metrics.csv/per_session_metrics.csv/class_geometry.csv。没有重跑训练或把开发/新增训练分数当成独立测试分数。

输出目录：`{OUT}`。报告目录：`{REPORT}`。主要文件：

- `trials.csv`、`session_inventory.csv`：UID/日期/session/角色/条件/onset/M-S/segment/block及空短场。
- `features/*.npz`：8条件各2223的真实z64、logits、概率、W/b，真实block2[37,16]及末块[4,16]时间张量用于结构审计；不把64维拆成时间轴，不进行动力学主张。
- `trial_coordinates_and_margins.csv`、`coordinates_*.npy`、`pca_*.npz`、四份`tsne_*.csv`：逐试次投影、余量、投影参数。
- `group_metrics.csv`、`per_date_metrics.csv`、`per_session_metrics.csv`、`class_geometry.csv`、`interclass_distances.csv`、`seed_summary.csv`、`geometry_vectors.npz`：汇总、逐类、完整64维方向。
- `paired_trial_transitions.csv`、`paired_transition_summary.csv`、`fixed_competitor_score_changes.csv`、`center50_figure_index.csv`：全部配对与逐次竞争分数证据。
- `split_half_reference.csv`、`split_half_draws.npz`、`block_intervals.csv`、`paired_block_intervals.csv`、`model_comparison_block_intervals.csv`、`block_bootstrap_*`：完整重采样计划和条件区间。
- `mode_control_*`、`mode_block_composition.csv`、`extreme_trial_influence_diagnostic.csv`：模式/块共同支持与极端影响诊断。
- `archive_reproduction.csv`、`extraction_audit.csv`、`FEATURE_SEAL.json`、`COMPLETION_AUDIT.json`、`ARTIFACT_SHA256.json`、`environment.json`：归档复现、输入不可变审计、完成验收及环境。

22组图均保存PNG和PDF；完整图索引见FIGURES.md。复现入口为新代码README与REPRODUCE.sh。仅使用既有mtenv，不需要下载或训练。

## 解释边界

这是当前被试、当前位置任务、当前预处理和已观察日期/场次的特征分布与分类边界回顾性分析。不能声称跨被试泛化、神经动力学漂移、概念漂移或低维流形稳定。模型表征受输入幅值、历史归一化、残余伪迹、M/S比例、任务块、样本量和监督训练范围共同影响；末场高影响块尤其不能忽略。共同平移/残差/散布是数学分解，不能自动对应生理机制。二维PCA仅解释41.52%源方差，t-SNE使用目标数据联合布局，只用于描述。

当前证据支持“第二场表征散布及若干方向明显变化，Moments把一批中心试次推过右类边界”；对“所有位置均超出自然波动”以及“扩展训练通过消除漂移而改善解码”均不支持如此强的解释。所请求的导出、复核、分析、绘图和中文报告已完成；本轮没有新训练或未完成的训练配置。
'''
 (REPORT/'REPORT.md').write_text(text,encoding='utf-8')
 files=sorted((REPORT/'figures').glob('*.png'));index='# 图表索引\n\n每组PNG与同名可放大PDF。全范围图保留全部展示试次；zoom图只改变显示界限，标题标注视野外点数。\n\n'
 for file in files:index+=f'- [{file.stem} PNG](figures/{file.name}) · [PDF](figures/{file.stem}.pdf)\n'
 (REPORT/'FIGURES.md').write_text(index,encoding='utf-8')
 print('REPORT',REPORT/'REPORT.md',flush=True)

def report():
 from .supplement import supplement
 from .plots import plots
 supplement();plots();write_report()
