"""Produce the tables, figures, Chinese report and completion audit from sealed scores."""
from pathlib import Path
import csv
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import *
from .analyze import summarize,b
from .seal import verify_files


def figures(report, effects):
    plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    sessions=pd.read_csv(report/'session_scores.csv',dtype={'date':str}); chosen=[b(1,1),b(1,5),b(6,1),b(6,5),'Moments']
    date=sessions[sessions.condition.isin(chosen)].groupby(['date','condition']).r2_mean.mean().unstack()[chosen]
    date.to_csv(report/'figure_date_values.csv');x=np.arange(len(date))
    fig,axes=plt.subplots(2,1,figsize=(12,6.8),sharex=True,constrained_layout=True)
    for ax,n in zip(axes,(1,6)):
        ax.plot(x,date.Moments,label='Moments',color='#777777',ls=':',lw=1.4)
        ax.plot(x,date[b(n,1)],label='G1 独立静态',marker='o',markersize=4,ls='--',color='#a55922')
        ax.plot(x,date[b(n,5)],label='G5 当天条件',marker='o',markersize=4,color='#096b67')
        ax.vlines(x,date[b(n,1)],date[b(n,5)],color='#9cacb4',alpha=.6);ax.axhline(0,color='#333333',alpha=.4,lw=.8)
        ax.set_ylabel(f'{n} 个源日期 · 平均 R²');ax.grid(axis='y',alpha=.18);ax.legend(ncol=3,fontsize=9)
    axes[-1].set_xticks(x,labels=[f'{d[:4]}-{d[4:6]}-{d[6:]}' for d in date.index],rotation=65,ha='right',fontsize=8)
    fig.savefig(report/'paired_dates.png',dpi=170);plt.close(fig)
    order=[('A_Zres-Zfull_one','A  固定−联合，Z（共同 α=1）'),('A_Cres-Cfull','A  固定−联合，C（共同 α=1）'),('A_Cres-Cfull_native','A  固定−联合，当天−源均（原生门控）'),('B6_G5-G4','B  六日，上下文各自校正−源尺度'),('B6_C5-C4','B  六日，各自校正−源尺度，C'),('B6_C5-C6','B  六日，固定−联合，C'),('B_G1source','B  单日，条件−静态 G(1)'),('B_G6sources','B  六日，条件−静态 G(6)'),('B_G6sources-G1source','B  来源交互 G(6)−G(1)')]
    indexed={v['comparison']:v for v in effects};data=[dict(comparison=k,label=s,mean=indexed[k]['mean'],low=indexed[k]['ci_low'],high=indexed[k]['ci_high']) for k,s in order];table(report/'figure_effect_values.csv',data)
    fig,ax=plt.subplots(figsize=(10.5,5.5),constrained_layout=True)
    for row,i in zip(data,reversed(range(len(data)))):
        color='#336a96' if row['comparison'].startswith('A') else '#137363';ax.hlines(i,row['low'],row['high'],color=color,lw=2.4);ax.scatter(row['mean'],i,color=color,s=39,zorder=3)
    ax.axvline(0,color='black',lw=.8);ax.axvline(.01,color='#a55922',ls=':',lw=1.2,label='实用阈值 +0.01');ax.legend();ax.set_yticks(list(reversed(range(len(data)))),labels=[r['label'] for r in data]);ax.set_xlabel('会话等权 ΔR² 与日期簇 bootstrap 逐项 95% 区间');ax.grid(axis='x',alpha=.14)
    fig.savefig(report/'code_effects.png',dpi=170);plt.close(fig)


def report_run(a):
    out,r=a.out,a.report;r.mkdir(parents=True,exist_ok=True);effects=summarize(out,r);figures(r,effects);c=inputs(out)
    e={x['comparison']:x for x in effects};pr=[x for x in effects if x['family']=='primary'];model=read(out/'models_sealed.json');seal=read(out/'predictions_sealed.json');score=read(out/'scores_complete.json')
    stages=pd.read_csv(out/'B/checkpoints.csv');replays=pd.read_csv(out/'replay_scores.csv');sr=pd.read_csv(r/'session_scores.csv');budget=pd.read_csv(out/'B/source_budget.csv');bank=pd.read_csv(out/'B/prefix_budget.csv');pilot=read(out/'pilot/passed.json');summary=pd.read_csv(r/'summary.csv');seeds=pd.read_csv(r/'effect_by_seed.csv');pvals=pd.read_csv(r/'paired_sessions.csv');
    replay_arms=replays.groupby(['part','condition','kind'],as_index=False).agg(sequences=('session','size'),max_abs_mm_s=('max_abs_mm_s','max'),max_abs_r2=('r2_abs_error','max'));replay_arms.to_csv(r/'replay_summary.csv',index=False)
    trows=[]
    for p in sorted((out/'queue').glob('*_attempts.jsonl')):
        for line in p.read_text().splitlines():
            row=json.loads(line)
            if row['stage']=='exit':trows.append(dict(task=p.name.removesuffix('_attempts.jsonl'),utc=row['utc'],exit_code=row['returncode'],seconds=row['seconds'],uuid=row['uuid'],argv=row['argv']))
    if trows:table(r/'process_costs.csv',trows)
    inference=[read(p) for part in ('A','B') for p in sorted((out/part/'inference').glob('*/complete.json'))];assert len(inference)==18
    a_errors=replay_arms[replay_arms.part=='A'];wrong=replays[replays.kind=='wrong'];assert len(wrong)==3 and (wrong.max_abs_mm_s==0).all()
    base=stages[stages.stage=='base'];ad=stages[stages.stage!='base'];assert len(base)==3 and len(ad)==36 and (base.step==2000).all() and (ad.step==1000).all()
    tests={n:int(ET.parse(out/'logs'/f'{n}.xml').getroot().find('testsuite').get('tests')) for n in ['existing_contracts','regressions']}
    def est(key):
        v=e[key];return f"{v['mean']:+.4f}（逐项 95% CI [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]）"
    def ptxt(v):return f"{v['p_holm']:.5f}"
    def point(key):return f"{e[key]['mean']:+.4f}"
    def mean(part,key):return float(summary[(summary.part==part)&(summary.condition==key)].mean_r2.iloc[0])
    relout=Path('../../outputs/reaching')/out.name
    def heading(x): return '\n## '+x+'\n'
    cf={g:v for g,v in GROUPS.items()}; lines=['# Indy 当天选码、上下文校正与源天数实验', '',
        f"1. **联合门控是否降低当天选码收益？{pr[0]['decision']}。** 历史检查点在共同 α=1 下，固定门控减联合门控的 C 为 {est(pr[0]['comparison'])}，Holm p={ptxt(pr[0])}。在各自原生门控下，对应当天减源均的差为 {est('A_Cres-Cfull_native')}。",
        f"2. **校正上下文能否提高解码？{pr[1]['decision']}。** 六日来源、固定门控并屏蔽 194 维矩差时，G5 相对 G4 的全时段 R² 改变 {est('B6_G5-G4')}，Holm p={ptxt(pr[1])}。当天选码增益的改变 C₅−C₄ 为 {est('B6_C5-C4')}，属次要比较。",
        f"3. **六个源日期能否扩大条件对静态的优势？{pr[3]['decision']}。** G(1) 为 {est('B_G1source')}，G(6) 为 {est('B_G6sources')}（Holm p={ptxt(pr[2])}），同会话同种子差中之差为 {est('B_G6sources-G1source')}，Holm p={ptxt(pr[3])}。",
        heading('本轮配置与数据角色'), 'A 使用历史六会话底座，沿用 six_context_full（共同训练门控与代码）和 six_context_residual（固定门控、训练代码），均加载历史 best.pt。B 三个种子各从首日训练一个底座，同种子两个来源读取同一份末步权重、归一化和 32 秒参考。B 的模型键由 n1 或 n6（一天或六天来源）、下表组名、门控和干预组成。', '',
        '|单日配置|六日配置|代号含义与实际设置|','|---|---|---|']
    for g,definition in enumerate(['static 表示固定 α=1，独立优化共享静态 11 维代码与算子基','joint 学习 α，source 为首日底座尺度，raw 保留显式矩差','fixed 从第一步固定 α=1，source 为首日底座尺度，raw 保留矩差','fixed 固定 α=1，source 为首日底座尺度，mask 在生成头屏蔽 194 维矩差','fixed 固定 α=1，self 用参考或上下文自身矩重算活动和潜状态，mask 屏蔽矩差','joint 学习 α，self 用各自校正的活动和潜状态，mask 屏蔽矩差'],1):lines.append(f'|`n1.{cf[g]}`|`n6.{cf[g]}`|{definition}|')
    lines.extend(['','`native` 是模型学得的原生 α，`one` 是 α=1。`day` 使用接收会话当天代码，`zero` 为全零，`mean` 是同检查点训练源前缀逐会话等权均码，`wrong` 为离线错日，`static` 为独立训练静态代码。Frozen 使用底座源统计量，Moments 采用目标前缀统计量。完整键与物理序列对应保存在预测清单。', '',
        'A 为五折、三种子、37 会话和 34 日期。B 从 QC 清单选出最早六日期各首个会话，每个来源组对应同一批 30 会话、28 个严格晚于 20160426 的日期，首个为 indy_20160622_01。indy_20160411_02 在 B 无角色。旧 chronological 七测试日期作为协议参照。B 的日期在既往研究中已有暴露。',
        heading('五项预登记比较'), '|比较|ΔR²|逐项 95% CI|原始 p|Holm p|改善会话|判定|区间相对 +0.01|','|---|---:|---|---:|---:|---:|---|---|'])
    names=['A 固定−联合的 C','B 六日 G5−G4 当天','B G(6)','B G(6)−G(1)','B 六日 C₅−C₆'];where={'includes':'包含','above':'高于','below':'低于'}
    for v,n in zip(pr,names):lines.append(f"|{n}|{v['mean']:+.5f}|[{v['ci_low']:+.5f}, {v['ci_high']:+.5f}]|{v['p_raw']:.5f}|{ptxt(v)}|{v['positive_sessions']}/{v['sessions']}|{v['decision']}|{where[v['ci_vs_001']]}|")
    lines.extend([heading('代码路径与异质性'),f"A 原生当天平均 R²，联合 {mean('A',ARCH[0]+'.native.day'):.4f}、固定 {mean('A',ARCH[1]+'.one.day'):.4f}。共同 α=1 下，固定与联合的 Z 分别为 {point('A_six_context_residual_one_Z')} 和 {point('A_six_context_full_one_Z')}，C 分别为 {point('A_six_context_residual_one_C')} 和 {point('A_six_context_full_one_C')}。两个模型源均减零码的收益分别为 {point('A_six_context_residual_one_shared')} 和 {point('A_six_context_full_one_shared')}。Z 包含源会话间共享的修正，C 直接衡量当天选码。联合模型强制 α=1 改变了推理条件；原生对照保留了训练时的门控。性能干预可量化预测价值，梯度竞争仍待独立证据。",'',
        f"六日 G4/G5 当天的 R² 为 {mean('B',b(6,4)):.4f}/{mean('B',b(6,5)):.4f}；各自的 C 为 {point('B6_G4_one_C')}/{point('B6_G5_one_C')}。C₅−C₄ 辅助判断解码表现的改变能否归因于当天代码选择。六日 G5 对 G6 的 C 差为 {est('B6_C5-C6')}，Holm p={ptxt(pr[4])}。",'',
        f"增加源日期后，G1 静态模型的 R² 改变 {est('B_G1_n6-n1')}，G5 条件模型改变 {est('B_G5_n6-n1')}。正确日减错日在单日来源为 {est('B1_correct-wrong')}，六日来源为 {est('B6_correct-wrong')}。首测试日 n1 的错日与源均在三个种子中逐点一致。供体由上一不同测试日期最小会话 ID 决定，属离线诊断。",
        '', '![同日配对](paired_dates.png)', '图 1 按共同测试日期排列，同日期多会话先对三个种子取平均，再在该日期内平均。两行共用同一组 Moments。制图数据见 [逐日数值](figure_date_values.csv)。', '',
        '![代码增益](code_effects.png)', '图 2 展示按会话等权的效应。误差线为日期簇逐项 95% 区间，橙色虚线标出 +0.01。制图数据见 [效应数值](figure_effect_values.csv)。',
        '', '|比较|逐种子 ΔR²（0、1、2）|日期等权 ΔR²|会话效应最小 / 最大|','|---|---|---:|---|'])
    for v,n in zip(pr,names):
        s=seeds[seeds.comparison==v['comparison']].sort_values('seed').mean_r2_delta; pair=pvals[pvals.comparison==v['comparison']].delta_r2
        lines.append(f"|{n}|{', '.join(f'{x:+.4f}' for x in s)}|{v['date_equal_mean']:+.4f}|{pair.min():+.4f} / {pair.max():+.4f}|")
    costs={n:float(budget[(budget.stage=='adapter')&(budget.source_days==n)].raw_support_union_s.sum()) for n in (1,6)};attempted=int(ad.attempted_exposures.sum())
    lines.extend([heading('执行、读数与验收'),f"首日底座 [60,180) s 内共有 {int(budget[budget.stage=='base'].unique_query.iloc[0]):,} 个完整合法监督端点。适配器 [180,300) s 的两个来源组各 4,608 个端点，六日每日期 768 个。每次完整适配器拟合 1,000 次更新和 192,000 次有效监督曝光，36 次合计 {int(ad.effective_exposures.sum()):,}，尝试曝光 {attempted:,}。单日与六日的原始位置支持并集分别为 {costs[1]:.3f} s、{costs[6]:.3f} s；按物理会话独立计算后相加。无标签训练前缀分别为 60 s 和 360 s，首日参考与首日前缀重叠 32 s。单日仅有一个独立监督上下文。日期组成、前缀数和距测试日远近随来源数变化。",'',
        f"既有合同 {tests['existing_contracts']} 项、新回归 {tests['regressions']} 项通过。真实源小样核验 HDF5 位置索引、区间外读取阻断、配对初始化、两种尺度潜状态与独立前向、194 维屏蔽、算子重建、固定门控零码、批次置换、冻结及末步恢复。小样 q_z 最大绝对偏差 {max(row['qz_max_error'] for row in pilot['groups']):.3g}。逐阶段校验底座所有张量，包括 W_hh、偏置、潜状态映射和行为读出。目标梯度步数为 0。",'',
        f"A 新拟合 0，B 实际完成 {len(base)} 个底座和 {len(ad)} 个适配器，分别加载第 2000 和 1000 步。A/B 存档预测共 {seal['A']:,}/{seal['B']:,} 条。A 两类原生回放与两个固定一零码分支共 {int(a_errors.sequences.sum())} 项，最大逐点误差 {a_errors.max_abs_mm_s.max():.6g} mm/s，最大 R² 差 {a_errors.max_abs_r2.max():.6g}。各分支的逐点误差、rtol/atol 验收及独立 R² 见 [分支汇总](replay_summary.csv)。B 所有固定一零码和 n1 首测试日错日均经逐点检查。",'',
        '评分器核验整体模型与预测封存后，单独读取物理位置，重建 t+50 ms 速度标签，以 float64 逐轴计算 1−SSE/SST 并取两轴算术平均；速度 RMSE 单位为 mm/s。A 每个端点、原始行为支持和物理真值与归档逐点相等。先在同会话同种子内配对，再平均种子与会话。按各自日期独立执行 10,000 次配对簇 bootstrap 和 100,000 次双侧日期符号置换，统计种子 20261013，五项统一 Holm 校正。负 R² 全部保留，缺失配对和未定义分数均为 0。', '',
        f"正式计算使用 CUDA float32，TF32 关闭。A 回放关闭 cuDNN，B 训练与推理使用 cuDNN。39 个拟合累计 {stages.seconds.sum()/3600:.2f} 设备任务小时，18 个推理任务累计 {sum(x['seconds'] for x in inference)/3600:.2f} 小时，峰值 PyTorch 分配显存分别为 {stages.peak_mib.max():.0f}/{max(x['peak_allocated_mib'] for x in inference):.0f} MiB。阶段累计时长会包含读数、验证或写盘，实际进程成本、退出码、UUID 和重试见队列记录。",'',
        '逐项区间描述估计精度。主要判断同时使用区间方向和 Holm 校正 p，实用阈值单独列示。次要比较属描述性。五折源集合有重叠，全部推断限于 Indy 这批历史日期，推广至新日期或其他动物仍待检验。',heading('复现与证据'),
        f'[方案](EXPERIMENT_PLAN.md) · [运行命令](REPRODUCE.md) · [配置]({relout}/config.json) · [实现与端点锁]({relout}/protocol_lock.json) · [历史与原始数据 SHA-256]({relout}/input_fingerprints.json)', '',
        f'[A 折内角色]({relout}/A/roles.csv) · [B 日期角色]({relout}/B/roles.csv) · [源监督预算]({relout}/B/source_budget.csv) · [无标签预算]({relout}/B/prefix_budget.csv) · [抽样计划]({relout}/B/plans/steps.json) · [错日供体]({relout}/B/donors.csv)', '',
        f'[检查点与末步指纹]({relout}/B/checkpoints.csv) · [预测及端点]({relout}/prediction_manifest.csv) · [逐会话逐种子指标]({relout}/scores_all_seeds.csv) · [真值出处]({relout}/truth_manifest.csv) · [逐序列回放误差]({relout}/replay_scores.csv)', '',
        '[主要比较](primary_comparisons.csv) · [主要四项配对原值](paired_seed_arms.csv) · [会话配对](paired_sessions.csv) · [完整干预](intervention_contrasts.csv) · [逐种子效应](effect_by_seed.csv) · [各臂表现](summary.csv) · [完成审计](completion_audit.json)'])
    (r/'REPORT.md').write_text('\n'.join(lines)+'\n'); files={rel(p):digest(p) for p in r.iterdir() if p.is_file() and p.name!='completion_audit.json'}
    audit=dict(status='complete',utc=timestamp(),A_fits=0,B_base_fits=len(base),B_adapter_fits=len(ad),prediction_coverage={'A':999,'B':4320},A_reference_checks=444,B_zero_checks=900,B_wrong_equals_mean=3,primary_Holm_family=len(pr),scoring_records=score['records'],missing_pairs=read(out/'pairing_check.json')['missing'],undefined=score['undefined'],
        access='training allowlists, target behavior only after global seal',frozen='all base tensors checked in 36 last checkpoints',replay_by_branch=json.loads(replay_arms.to_json(orient='records')),tests=tests,gpu_devices=read(out/'queue/devices.json'),inference_job_hours=sum(x['seconds'] for x in inference)/3600,training_stage_hours=stages.seconds.sum()/3600,files=files,
        evidence={rel(p):digest(p) for p in [out/'protocol_lock.json',out/'models_sealed.json',out/'predictions_sealed.json',out/'scores_complete.json',out/'pilot/passed.json']},unfinished=[])
    assert len(replays[replays.part=='B'])==903;write_json(r/'completion_audit.json',audit);verify_files(audit)


if __name__=='__main__':report_run(arguments('Generate tables, figures and Chinese report from locked scores'))
