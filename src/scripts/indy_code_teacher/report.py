"""Generate the Chinese results report from the sealed experiment and scored tables."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .spec import *

def figures(report,pairs,source,t):
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for ax,(b,role) in zip(axes.flat,[(b,role) for b in BRANCHES for role in ('train','validation')]):
        v=source[(source.branch==b)&(source.scope==role)&(source.comparison=='own_teacher_minus_F0')].sort_values('session')
        ax.bar(np.arange(len(v)),v.delta,color=np.where(v.delta>=0,'#217078','#b45443'))
        ax.axhline(0,color='#424242',lw=.8);ax.set_title(b+' / '+role);ax.set_ylabel('own teacher minus F0 (R²)')
        ax.set_xticks(range(len(v)),[x[7:] for x in v.session],rotation=75,fontsize=7)
    fig.savefig(report/'teacher_late.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,constrained_layout=True)
    for i,b in enumerate(BRANCHES):
        for j,k in enumerate(('mse','static','direct')):
            ax=axes[i,j];x=pairs[(pairs.branch==b)&(pairs.comparison=='selected_KD_minus_'+k)].groupby('session')[['left','right']].mean()
            ax.plot([-.5,1],[-.5,1],color='#9da5ae',lw=1);ax.scatter(x.right,x.left,c='#20677a',s=25)
            ax.set_title(b+' / '+k);ax.set_xlabel('selected comparator R²');ax.set_ylabel('selected KD R²')
    lo=min(pairs[pairs.comparison.str.startswith('selected_KD_minus_')].right.min(),t.r2_mean.min())-.02
    for ax in axes.flat:ax.set_xlim(max(-1.5,lo),.85);ax.set_ylim(max(-1.5,lo),.85)
    fig.savefig(report/'kd_paired.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True,constrained_layout=True)
    for ax,b in zip(axes,BRANCHES):
        name=read(report.parents[1]/'outputs/reaching'/report.name/'selection.json')['selected'][b]['kd']
        v=t[(t.branch==b)&(t.model==name)].pivot(index='session',columns='condition',values='r2_mean')
        ks=['day','student_mean','teacher_mean','nearest','farthest','random'];values=v[ks].values
        ax.plot(range(len(ks)),values.T,color='#92a8b1',alpha=.55,lw=.8);ax.plot(range(len(ks)),values.mean(0),color='#893f25',marker='o',lw=2)
        ax.set_xticks(range(len(ks)),ks,rotation=25,ha='right');ax.set_title(f'{b} / {name}');ax.set_ylabel('session R²')
    fig.savefig(report/'code_swaps.png',dpi=160);plt.close(fig)

def fmt(x):return f'{x:+.5f}'

def render(a):
    out,report=a.out,a.report
    primary=pd.read_csv(report/'primary.csv');effects=pd.read_csv(report/'all_contrasts.csv')
    pairs=pd.read_csv(report/'paired_seeds.csv');source=pd.read_csv(report/'teacher_by_session.csv')
    t=pd.read_csv(report/'test_by_session.csv'); im=pd.read_csv(report/'validation_imitation.csv'); teachers=pd.read_csv(report/'teachers.csv')
    budget=pd.read_csv(out/'label_budget.csv');cost=pd.read_csv(out/'fit_costs.csv'); eq=pd.read_csv(out/'equivalence.csv')
    vc=read(out/'selection.json');chosen=vc['selected'];pre=read(out/'registry.json');src=read(out/'source_rescore.json')
    proc=pd.DataFrame([json.loads(x) for x in (out/'queue/processes.jsonl').read_text().splitlines()])
    gpu=proc[(proc.action=='exit')&proc.uuid.fillna('').ne('')];gpu_h=gpu.seconds.sum()/3600
    def row(b,name,scope='test'):return effects[(effects.branch==b)&(effects.comparison==name)&(effects.scope==scope)].iloc[0]
    def interval(r):return f"{fmt(r.estimate)} [{fmt(r.lo)}, {fmt(r.hi)}]"
    def two(name,scope='test'):return '，'.join(b+' '+interval(row(b,name,scope)) for b in BRANCHES)
    figures(report,pairs,source,t)
    lines=['# Indy 源会话代码教师与无标签上下文学生实验报告','',
        '## 五个研究问题','',
        '1. **前段监督能否改善同会话后段？** 对 F0 的后段 ΔR²，19 个训练会话为 '+two('own_teacher_minus_F0','train')+'；4 个源验证会话为 '+two('own_teacher_minus_F0','validation')+'。括号内为按接收日期成簇的逐项 95% 区间。四个验证日的样本量限制了推断精度。',
        '2. **自己的教师码是否优于其他源日和源教师均码？** 在四个验证日，自己的代码减跨日供体平均表现为 '+two('own_teacher_minus_cross_date_average','validation')+'；减实际均码预测为 '+two('own_teacher_minus_teacher_mean','validation')+'。训练接收者排除了本会话整个日期，完整供体结果见交叉矩阵。',
        '3. **蒸馏是否改善留出日解码？** 四日验证选定 KD 后，等更新 KD−MSE 为 '+two('selected_KD_minus_C-MSE-1000')+'；补足教师标签曝光后的 KD−MSE 为 '+two('selected_KD_minus_C-MSE-8600')+'。主比较使用各自验证选定的 MSE 预算，校正判定见下表。',
        '4. **能否超过静态与全源普通模型？** 对各分支选出的最强静态基线，差值为 '+two('selected_KD_minus_static')+'；对全源普通模型，差值为 '+two('selected_KD_minus_direct')+'。'+ ' '.join(f"{b} 的三项主比较有 {sum(primary[primary.branch==b].direction=='正向')}/3 项支持 KD 占优。" for b in BRANCHES),
        '5. **底座之间是否一致？** 同一 λ、同种子、同一测试会话下，多底座减单底座的蒸馏增益，λ=0.1 为 '+interval(row('B19-B1','C-KD01-1000_between_base_gain'))+'，λ=1 为 '+interval(row('B19-B1','C-KD1-1000_between_base_gain'))+'。分支自身选出的配置和配对统计如下。','',
        '## 本轮执行与配置','',
        '仅使用 Indy，前 16 个物理日期的 19 个会话训练，随后 4 个源日期做候选选择和源诊断，最后 14 日各一会话做正式测试。两种底座各用种子 0、1、2 重新训练。每个坐标系使用独立底座、F0、速度尺度与修正基。原始 37 个数据文件与 QC 的 SHA-256 相符。历史训练结果用于提出研究问题。',
        '', '| 完整模型代号 | 对应设置 |','|---|---|',
        '| B1、B19 | 单会话或 19 会话预训练，分别 2,000 步。其余共享训练均使用 19 个会话。 |',
        '| MOM、F0 | MOM 为本会话前缀校正后的底座。F0 在 19 会话预热 1,000 步，使用当天 G5 生成码。 |',
        '| T-F0、T-Z | 每个源会话分别从 F0 当天码、零码出发，只优化 11 个系数。两条 200 步轨迹共保存 22 个候选。 |',
        '| C-MSE-1000、C-MSE-8600 | C 表示上下文条件生成器，MSE 表示真实速度监督，数字为同一轨迹的更新步。 |',
        '| C-KD01-1000、C-KD1-1000 | KD01、KD1 分别对教师标准化二维速度 MSE 乘 0.1、1；同一初始化与真实 batch，1000 步。 |',
        '| S-MSE-1000、S-KD01-1000、S-KD1-1000 | S 为固定 F0 修正基的跨日共享 11 维码；纯速度或两种蒸馏权重，均从零码学习。 |',
        '| I-MSE-2000、I-MSE-9600 | I 为独立训练的静态修正基及共享码。两次检查点共用同一轨迹。 |',
        '| D-MSE-4000、D-MSE-11600 | D 为普通编解码器从头端到端训练，真实标签来自全部训练会话。 |','',
        '解码器 96 通道、16 维潜状态、秩 8、共享 11 维码，固定 α=1。R 与 C 用各自前缀校正，分块 4 秒，q_z 使用同一份校正活动经冻结底座重算并丢弃每块前 99 步。生成头的 194 维原始矩差清零。每个 query 重置 GRU。基础模型及普通模型从第一步使用接收会话的 60 秒 Moments。速度尺度按各分支底座许可池的唯一端点等权估计。','',
        '## 正式测试与源验证选择','',
        '| 底座 | 选中蒸馏 | 选中纯监督 | 选中静态 | 选中普通 |','|---|---|---|---|---|']
    for b,v in chosen.items():lines.append('| '+' | '.join([b,*[v[k] for k in ('kd','mse','static','direct')]])+' |')
    lines+=['','| 底座 | KD 减比较臂 | KD / 对照 R² | ΔR² 与 95% CI | p / Holm p | 改善日 | 负 R² 会话 KD / 对照 | ΔRMSE mm/s | 判定；区间相对 +0.01 |','|---|---|---|---|---|---|---|---|---|']
    for r in primary.itertuples():
        lines.append(f'| {r.branch} | {r.comparison.split("_")[-1]} | {r.left_mean:.4f} / {r.right_mean:.4f} | {interval(r)} | {r.p:.5f} / {r.holm:.5f} | {r.positive}/14 | {r.left_negative}/{r.right_negative} | {r.rmse_delta:+.3f} | {r.direction}；点{r.estimate_vs_001}，区间{r.ci_vs_001} |')
    lines+=['','同会话同种子先配对，会话内平均三个种子，会话等权。按日成簇 bootstrap 10,000 次，按项目实现枚举全部 16,384 种日期符号，六项统一 Holm，阈值 0.05。每个测试日一个会话，所以日期等权敏感性与主估计一致。负 R² 保留。逐种子效应、每对分值和 RMSE 见表。','',
            '![KD 对强基线的逐日配对](kd_paired.png)','','## 源教师与代码替换','',
            '| 接收角色 | 底座 | 本教师减 F0 | 本教师减 Moments | 本教师减教师均码 | 本教师减错配供体 |','|---|---|---|---|---|---|']
    for role in ('train','validation'):
        for b in BRANCHES:
            lines.append('| '+' | '.join([role,b,*[interval(row(b,'own_teacher_minus_'+k,role)) for k in ('F0','MOM','teacher_mean','cross_date_average')]])+' |')
    lines+=['','训练后段展示了同一会话跨时段的修正能力。四个源验证日的共享参数未用这些日期的标签更新，各验证教师可用本会话前段标签。每个坐标系具有 336 个训练和 76 个验证接收者×跨日供体配对。每个供体先独立评分，再日期内、日期间平均。均码则先平均代码再实际产生预测。','',
            '| 验证日 | 底座 | 本教师 R² | 教师减 F0 | 教师减均码 | 教师减跨日供体 | F0 / 选定 MSE / KD 对教师的标准化 MSE | F0 / MSE / KD 真实 R² |','|---|---|---|---|---|---|---|---|']
    for b in BRANCHES:
        for date in sorted(im.date.unique()):
            vs=source[(source.branch==b)&(source.scope=='validation')&(source.date==date)].set_index('comparison')
            ii=im[(im.branch==b)&(im.date==date)&(im.condition=='day')].set_index('model')
            order=['F0',chosen[b]['mse'],chosen[b]['kd']]
            cols=lambda key:' / '.join(f'{ii.loc[c,key]:.4f}' for c in order)
            lines.append('| '+' | '.join([str(date),b,f"{vs.loc['own_teacher_minus_F0','left']:.4f}",*[fmt(vs.loc['own_teacher_minus_'+k,'delta']) for k in ('F0','teacher_mean','cross_date_average')],cols('teacher_mse_standardized'),cols('r2_mean')])+' |')
    z0=int(((teachers.init=='T-Z')&(teachers.step==0)).sum());st0=int((teachers.step==0).sum())
    lines+=['',f'138 个教师中，{(teachers.init=="T-Z").sum()} 个选自零初始化轨迹，{z0} 个最终代码仍为全零，{st0} 个选在第 0 步。训练与验证后段各会话的恶化及所有候选都保留。','',
            '![源教师后段相对 F0 的逐会话效应](teacher_late.png)','','## 无标签当天代码与共享修正','',
            '| 底座与所选 KD | 当天减学生均码 | 当天减教师均码 | 当天减最近日 | 当天减最远日 | 当天减随机日 |','|---|---|---|---|---|---|']
    for b in BRANCHES:
        c=chosen[b]['kd'];lines.append('| '+' | '.join([b+' '+c,*[interval(row(b,c+'_day_minus_'+k)) for k in ('student_mean','teacher_mean','nearest','farthest','random')]])+' |')
    lines+=['','换码沿用接收者的 Moments，由同一修正基重建全部有效算子。最近日、最远日及随机日可来自未来日期，均为离线诊断。源学生均码与源教师均码均先在训练日期内平均，再对日期等权。','',
        '| 底座 | λ | 共享静态 KD−MSE | 条件增益减共享静态增益 |','|---|---|---|---|']
    for b in BRANCHES:
        for c,ss,lam in zip(CONDITIONS[2:],SHARED[1:],[.1,1]):
            lines.append(f"| {b} | {lam} | {interval(row(b,ss+'_minus_static_MSE'))} | {interval(row(b,c+'_conditional_minus_static_KD_gain'))} |")
    lines+=['','![当天、源均码及三种错日代码](code_swaps.png)','','## 标签曝光、选择成本和运行环境','',
        '原始时间戳得到训练 P 170,543 个端点，教师拟合 45,143 个、局选 10,943 个，训练 Q 56,543 个。每步使用同一来源会话的 128 个 Q 外和 64 个 Q 内端点。按更新日志的实际会话与端点哈希逐步对照登记表，所有候选均覆盖 56,086 个教师拟合及局选合法点。不同日期端点重复次数不同；标签总曝光相同的轨迹仍具有不同曝光分布。','',
        '| 分支内单候选 | 累计真实标签曝光 | 新增软目标曝光 |','|---|---:|---:|',
        '| 常规 MSE 学生、独立静态、全源普通 | 768,000 | 0 |',
        '| 曝光匹配 MSE 学生、独立静态、全源普通 | 2,227,200 | 0 |',
        '| 选定 λ 的 KD 学生或固定基共享 KD，计底座、预热和训练教师 | 2,227,200 | 64,000 |',
        '', '每个坐标系底座/预热分别使用 384,000/192,000 次真实标签，19 个训练教师两种初始化再用 1,459,200 次；4 个验证教师两种初始化另用 307,200 次，仅进入诊断。λ 搜索实际运行两条条件 KD 和两条共享 KD，每条额外 192,000 个真实、64,000 个软目标曝光。纯监督长短检查点共享轨迹。底座 [60,180) 与教师拟合及局选重合，P 覆盖教师与预热时间段，Q 是 P 的子集。后段保持隔离。',
        '',f"实测 {len(cost)} 条拟合，{int(cost.effective_steps.sum()):,} 个有效更新。完整搜索 GPU 子进程合计 {gpu_h:.3f} 卡时（包括数据加载、训练、源选择和诊断、最终预测及复演）。各拟合实际更新区间计时合计 {cost.seconds.sum()/3600:.3f} 卡时，峰值分配 {cost.peak_allocated_mib.max():.0f} MiB。验证教师局选共 {int(budget[budget.role=='validation'].local_selection_evaluation.sum()):,} 次评分标签曝光；训练教师局选共 {int(budget[budget.role=='train'].local_selection_evaluation.sum()):,} 次。拟合重复尝试 {int(cost.excess_attempt_steps.sum())} 步。候选验证日、预算和同日会话的详细成本见机器表。",
        '', '## 证据、验收与范围','',
        f'目标 3,108 条逻辑预测全部以 float64 独立计算逐轴 SSE/SST、两轴平均 R² 与 mm/s RMSE。零码相对 Moments 的最大逐点误差 {eq.zero_max_mm_s.max():.8g} mm/s，最大平均 R² 误差 {eq.zero_delta_R2.max():.3g}。同一坐标系内四个学生注入同一教师均码后预测一致。另行复算源验证 {src["validation"]} 条和后段 {src["late"]} 条，平均 R² 最大差 {src["max_r2_difference"]:.3g}。物理端点、支持、权重、权限、覆盖和 GPU 复演见完成审计。',
        '', '实测结果限于 Indy 的这些历史日期。训练后段同时受源日期复用影响，四个验证日期承担了选模；正式测试仅有 14 个日期。次要比较的区间为逐项区间。解释修正的会话专属性需要结合错日、均码和共享静态效应，神经生理机制与其他动物的推广仍待验证。','',
        '[实验登记](EXPERIMENT_PLAN.md) · [复现命令](REPRODUCE.md) · [六项主要比较](primary.csv) · [全部效应与日期敏感性](all_contrasts.csv) · [分种子](effect_by_seed.csv) · [逐种子配对](paired_seeds.csv) · [源验证模仿](validation_imitation.csv) · [完整交付审计](completion_audit.json)']
    base='../../outputs/reaching/'+out.name+'/'
    links=[('角色','roles.csv'),('许可池','permission_pools.csv'),('数据指纹','inputs.json'),('环境','environment.json'),('方案锁','implementation_lock.json'),('模型与权重指纹','models_sealed.json'),('源验证候选','validation_scores.csv'),('选择回执','selection.json'),('选定教师','models'),('源错配矩阵','source_teacher_cross.csv'),('跨日供体','donors.csv'),('标签预算','label_budget.csv'),('日期和区间曝光','exposure_by_interval.csv'),('拟合成本','fit_costs.csv'),('分候选累计成本','cost_by_candidate.csv'),('GPU 调用及退出码','queue/processes.jsonl'),('最终预测清单','prediction_manifest.csv'),('最终评分','test_scores.csv'),('零码与共码核验','equivalence.csv'),('GPU 复演','replay')]
    lines+=['','## 完成情况与解释','',
        '本轮实际完成 6 个底座、6 个 F0、276 条代码教师轨迹与 138 个选定教师，18 条条件学生、18 条冻结基共享代码、6 条独立静态及 6 条普通轨迹。正式计划内未完成项为 0。两个底座分支的普通模型分别训练并使用本分支速度尺度。']
    for b in BRANCHES:
        kd=chosen[b]['kd']; mse=chosen[b]['mse']; obs=im[(im.branch==b)&(im.condition=='day')].groupby('model')[['r2_mean','teacher_mse_standardized']].mean()
        gt=row(b,'own_teacher_minus_F0','validation'); matched=row(b,'selected_KD_minus_C-MSE-8600')
        dec='更接近' if obs.loc[kd,'teacher_mse_standardized']<obs.loc[mse,'teacher_mse_standardized'] else '更远离'
        lines+=['',f"{b} 的四个验证日，选定 KD 相比选定 MSE 在预测上{dec}监督教师，真实速度 R² 改变 {fmt(obs.loc[kd,'r2_mean']-obs.loc[mse,'r2_mean'])}。教师相对 F0 的同会话后段差为 {fmt(gt.estimate)}，学生相对曝光匹配 MSE 的正式测试差为 {fmt(matched.estimate)}。这两项分别衡量已知源会话标签所能找到的修正和无标签生成器跨日迁移的表现。"]
    lines+=['',' · '.join(f'[{k}]({base}{v})' for k,v in links)]
    (report/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('report generated',report/'REPORT.md',flush=True)
if __name__=='__main__':render(args(__doc__))
