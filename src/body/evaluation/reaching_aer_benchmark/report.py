"""Render a concise, evidence-linked research report from completed machine tables."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from src.body.data.reaching_aer_benchmark.contracts import timestamp


def number(value):
    return '不可评分' if value is None else f'{value:.4f}'


def table(headers,rows):
    clean=lambda v:str(v).replace('|','/').replace('\n',' ')
    lines=['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']
    return '\n'.join(lines+['| '+' | '.join(map(clean,r))+' |' for r in rows])


def render(root:Path):
    def load(name):
        path=root/name
        if not path.exists():
            raise RuntimeError(f'Report requires actual results: {name}')
        return json.loads(path.read_text())
    primary=load('tables/core_primary_statistics.json')
    descriptive=load('tables/descriptive_statistics.json')
    secondary=load('tables/secondary_statistics.json')
    external=load('tables/external_statistics.json')
    diagnostic=load('tables/diagnostic_statistics.json')
    costs=load('tables/costs.json')
    capacity=load('tables/capacity_sensitivity.json')
    target_costs=load('tables/target_cost_records.json')
    qc=load('manifests/data_qc.json')
    outcomes=[]
    def decision(rows):
        states=[r.get('status','insufficient evidence') for r in rows]
        if states and all(s=='supported' for s in states):
            return 'supported'
        if any(s=='supported' for s in states):
            return 'partially supported'
        if states and all(s=='not supported' for s in states):
            return 'not supported'
        return 'insufficient evidence'
    a=[r for r in primary if r['family']=='A_replication' and r['animal']=='loco']
    akey=[r for r in a if r['comparison'] in ('AER - frozen','AER - moments')]
    astat=next(r for r in descriptive if r['design']=='A/loco/fivefold' and r['method']=='aer' and r['context_seconds']==60)
    astatus=decision(akey)
    if astat['mean'] is None or astat['mean']<=0:
        astatus='not supported' if astat['ci95'] and astat['ci95'][1]<0 else 'insufficient evidence'
    outcomes.append(dict(question=1,status=astatus,claim='Loco动物内日期留出AER解码及相对frozen/moments改善'))
    context=[r for r in secondary if r['analysis'] in ('context_code_given_empirical_gate','gate_given_context_code',
             'code_gate_interaction','empirical_moments_dependency') and r['context_seconds']==60]
    context_signal=any(r.get('ci95') and (r['ci95'][0]>0 or r['ci95'][1]<0) for r in context)
    outcomes.append(dict(question=2,status='partially supported' if context_signal else 'insufficient evidence',claim='已分别量化moments/gate/code依赖及交互；描述性诊断不构成可加的机制贡献比例'))
    transfer=[r for r in primary if r['family']=='B_transfer']
    direction_states=[]
    for animal in ('indy','loco'):
        subset=[r for r in transfer if r['animal']==animal and '/natural:' in r['comparison']]
        absolute=next(r for r in descriptive if r['animal']==animal and r['design'].startswith('B/') and r['design'].endswith('/natural') and r['method']=='aer' and r['context_seconds']==60)
        state=decision(subset)
        if absolute['mean'] is None or absolute['mean']<=0:
            state='not supported' if absolute['ci95'] and absolute['ci95'][1]<0 else 'insufficient evidence'
        direction_states.append(dict(status=state))
    tstatus=decision(direction_states)
    outcomes.append(dict(question=3,status=tstatus,claim='双向无标签迁移；须同时检查绝对R²、配对增量与有监督修复'))
    joint=[r for r in primary if r['family']=='C_noninferiority']
    outcomes.append(dict(question=4,status=decision(joint),claim='两动物、两预算、with/without AER的实用非劣效；界0.01'))
    extprimary=[r for r in external['contrasts'] if r['family']=='D_primary']
    outcomes.append(dict(question=5,status=decision(extprimary),claim='统一协议下AER相对MPA/NoMAD的配对改善'))
    outcomes.append(dict(question=6,status='supported',claim='在已测CPU硬件和本轮预算下得到可核验的精度/数据/时间/存储取舍；不外推能耗'))
    outcomes.append(dict(question=7,status='insufficient evidence',claim='第三动物与前瞻新数据的泛化：现有两动物历史暴露数据无法回答'))
    measured=[]
    for group in ('core','external'):
        methods=sorted({r['method'] for r in target_costs if r['group']==group})
        for method in methods:
            part=[r for r in target_costs if r['group']==group and r['method']==method and
                  (r.get('context_seconds') in (0,60)) and (group!='external' or r['version']=='unified')]
            latency=[r['batch1_inference_s']*1000 for r in part if 'batch1_inference_s' in r]
            if latency:
                measured.append((group,method,len(latency),number(float(np.median(latency))),
                                 max(r.get('target_trainable_parameters',0) for r in part)))
    lines=['# AER 跨动物有效性、联合训练与外部基线比较',f'生成时间：{timestamp()}。正式状态以 COMPLETION_AUDIT.json 为准。',
        '## 七个问题',table(['问题','结论状态','判定对象'],[(r['question'],r['status'],r['claim']) for r in outcomes]),
        '## 数据与可识别性',
        f'重新核验{len(qc)}个文件，纳入{sum(r["eligible"] for r in qc)}个；Indy37会话/34日期，Loco10会话/10日期。官方文件校验、完整SHA256、元数据、神经质量及行为可评分性分开保存。没有按运动强弱或测试表现挑选会话。全部数据均有历史暴露或无法证明未暴露，不能称为全新确认集。',
        '主轨道使用M1 96输入槽位，跨动物不假设神经元一一对应。主输入28ms闭区间计数、4ms步长、100端点，完整原始神经支持424ms。标签为固定4ms行为网格得到的finger velocity，单位mm/s，当前标签为v(t+50ms)。归一化、模型及选择均由本scope许可训练/验证数据拟合；目标适配接口只有神经数据。',
        'A/C按日期五折；同日会话同组，每日期恰好测试一次。另做按日期向后敏感性。B双方向分别只用源动物选择，再共同锁定后开放监督诊断。三seed先在会话内平均，主分析会话等权、日期整簇重采样10000次，附日期等权敏感性。fold、seed、窗口不是独立动物。',
        'CV训练集重叠、日期依赖、历史Indy架构开发和仅两动物限制保留；bootstrap与多重校正不能消除这些限制。',
        '低速度方差会使R²对相同物理误差更敏感；逐会话同时保存方差与RMSE，并显示全部纳入会话，未据此删除或重新加权主分析。零方差的R²记为null并明确分母。',
        '![方差与性能](../figures/velocity_variance_and_performance.png)',
        '## 1. Loco内部复现',
        f'AER的会话等权平均R²={number(astat["mean"])}，中位数={number(astat["median"])}，95%日期簇CI={astat["ci95"]}；负R²会话比例={number(astat["negative_r2_fraction"])}。绝对R²仍为负时，即使相对改善也不称成功解码。',
        table(['比较','配对ΔR²','95%CI','Holm p','状态'],[(r['comparison'],number(r.get('mean')),r.get('ci95'),number(r.get('holm_p')),r['status']) for r in a]),
        '同基础checkpoint的frozen/moments/完整AER与独立重训的静态模型分别解释；普通多会话GRU使用许可标签并集，额外监督与训练曝光不能归因于适配结构。',
        '![Loco复现](../figures/loco_replication.png)',
        '按日期向后与30秒context是预登记敏感性：',
        table(['设计','动物','context秒','AER平均R²','95%CI'],[(r['design'],r['animal'],r['context_seconds'],number(r['mean']),r['ci95']) for r in descriptive if r['method']=='aer' and r['design'].startswith('A/') and ('chronological' in r['design'] or r['context_seconds']==30)]),
        '## 2. Context的依赖与交互',
        table(['动物','诊断','配对效应','描述性95%CI'],[(r['animal'],r['analysis'],number(r['mean']),r['ci95']) for r in context]),
        '固定code保留目标moments和gate；固定gate取1；交互为 full−fixed_gate−fixed_code+fixed_both。mean/donor来自同fold、seed、checkpoint坐标系并重新生成算子。实际gate/code/矩阵差异见 actual_parameter_differences.json；同checkpoint干预表示依赖，静态重训表示在相应信息条件下的模型能力。差值不相加为贡献百分比，也不唯一识别生理机制。',
        '## 3. 双向无标签迁移与监督修复',
        table(['目标','比较','AER绝对R²','ΔR²','Holm p','状态'],[(r['animal'],r['comparison'],number(r.get('absolute_a_mean')),number(r.get('mean')),number(r.get('holm_p')),r['status']) for r in transfer]),
        'natural/matched均报告。匹配子集按事前随机身份生成，仅1次重复；许可源会话数、唯一标签支持及有效更新曝光见成本表。反方向验证不用于本方向选择。',
        '5/30/60秒标签中最后20%用于验证，所有标签均计入预算；共同query避开first60s和完整支持。只修复读出、只修复rank8输入、两者联合，其他AER和源归一化冻结。改善只表示该路径能修复部分误差，不能唯一证明坐标、神经单元或生理状态失配。',
        'Loco同会话Ridge/GRU采用60/20/20时间划分，是另列的监督参照；不称数学上界，不与无标签方法同表排名。',
        table(['目标动物','修复','标签秒','修复后平均R²','相对无标签AER ΔR²','描述性95%CI'],[(r['animal'],r['repair'],r['label_seconds'],number(r.get('absolute_a')),number(r.get('mean')),r.get('ci95')) for r in diagnostic['contrasts']]),
        table(['同会话监督参照','平均R²','中位数','95%CI','负R²比例'],[(r['method'],number(r['mean']),number(r['median']),r['ci95'],number(r['negative_r2_fraction'])) for r in diagnostic['same_session_supervised_reference']]),
        '![监督诊断](../figures/supervised_diagnostics.png)',
        '## 4. 联合训练',
        table(['动物','预算/模型','Joint−Specialist','同时单侧下界','NI(0.01)'],[(r['animal'],r['comparison'],number(r.get('mean')),number(r.get('simultaneous_lower')),r['status']) for r in joint]),
        '只有Bonferroni族大小8的单侧日期簇下界>−0.01才支持非劣；附0.005/0.02敏感性。未显著不同不是没有损失。固定总预算包含每只动物自身数据减少；固定每动物曝光允许联合总预算增加。实际随机抽样的唯一端点数仍可能略异，逐阶段实际值完整披露。',
        '动物专属输入+共享主体及AER增量差异另列次要描述性结果。预登记两成员联合ensemble匹配约两个specialist的总参数量，仅平均物理预测，不平均代码；重叠seed对先在会话内平均。其训练计算与单目标推断成本也增加，不能解释为纯隐藏层宽度效应。',
        '训练抽样按动物均衡；源验证按会话等权，因此验证会话数较多的动物在联合模型的checkpoint选择中权重较大。这是已锁定实现的限制。',
        table(['动物','预算/输入设计','联合AER增量−专用AER增量','描述性95%CI'],[(r['animal'],r['analysis'].replace('/AER_increment_difference',''),number(r['mean']),r['ci95']) for r in secondary if r['analysis'].endswith('/AER_increment_difference') and r['context_seconds']==60]),
        table(['动物','ensemble预算/方法','ΔR²','同时单侧下界','次要NI状态'],[(r['animal'],r['budget']+'/'+r['method'],number(r.get('mean')),number(r.get('simultaneous_lower')),r['status']) for r in capacity['contrasts']]),
        '![主比较](../figures/core_paired_contrasts.png)',
        '## 5. 外部方法',
        table(['监督预算','context秒','比较','ΔR²','Holm p','状态'],[(r['budget'],r['context_seconds'],r['comparison'],number(r.get('mean')),number(r.get('holm_p')),r.get('status','insufficient evidence')) for r in extprimary]),
        '原生算子/小规模训练检查不等同于论文性能完整复现；不拿论文表格与本项目数字排名。统一20ms计数/400ms完整预测链使用共同标签、query与源权限；原生时间敏感性保留各自分箱/支持，差异完整另列。source-only与multisource分开。SNN/no-MPA、LFADS/no-NoMAD、GRU/no-AER的绝对性能和适配增量均保存。',
        'NoMAD作者原生train_epoch因函数签名不一致而不兼容；本项目调用未修改的作者_step并使用公开eager模式，训练、冻结和保存恢复检查通过。结果应称本项目注册的NoMAD变体，不能称原生入口完整复现。MPA的20步原生开发检查通过，仍未复现论文性能。统一主比较为五折；原生时间敏感性只在事前固定fold0，排名变化只能在共同子集上解释。',
        'NoMAD行为预测明确由aligned generator states接到冻结的源current线性读出。作者aligned对象的predicted_behavior字段只是输入占位符，不能直接评分；早期合成检查未覆盖此接线，已在任何正式预测前补充NumPy独立读出、新进程恢复和冻结检查。作者demo使用带3个lag的Wiener/Ridge读出，本项目使用无额外历史的源current读出；“原生神经时间表示”也不代表完整作者Wiener链。详见 TECHNICAL_NOTE_NOMAD_FROZEN_INFERENCE.md。',
        table(['监督预算','方法','context60平均R²','中位数','95%CI','负R²比例'],[(r['budget'],r['method'],number(r['mean']),number(r['median']),r['ci95'],number(r['negative_r2_fraction'])) for r in external['descriptive'] if r['version']=='unified' and r['context_seconds']==60]),
        table(['监督预算','自身适配增量','context秒','ΔR²','描述性95%CI'],[(r['budget'],r['comparison'],r['context_seconds'],number(r.get('mean')),r.get('ci95')) for r in external['contrasts'] if r['version']=='unified' and r['comparison'] in ('aer - gru','mpa - snn','nomad - lfads')]),
        table(['监督预算','方法','context秒','原生时间−统一 ΔR²','描述性95%CI'],[(r['budget'],r['method'],r['context_seconds'],number(r.get('mean')),r.get('ci95')) for r in external['time_sensitivity']]),
        '详见 [外部实现审查](../protocol/EXTERNAL_IMPLEMENTATION_REVIEW.md) 与外部训练锁、原生检查日志及环境清单。',
        '![外部比较](../figures/external_comparison.png)',
        '## 6. 成本与部署取舍',
        f'A/B/C两阶段累计实测训练耗时为{costs["core_training_worker_hours"]:.2f} CPU worker小时，不等于整批wall-clock。各阶段更新、实际唯一标签支持、抽样曝光、checkpoint存储，以及一个联合模型对两个专用模型的成本见 costs.json。',
        'AER目标梯度更新为0；target context为30/60秒。共享训练参数、生成代码、适配参数和推断时延分别报告。batch1计时为resident输入、2次warmup后10次平均，不含磁盘/传输。CPU进程峰值RSS不是单模型峰值显存，不能报告成GPU测量。SNN软件运行时间不能推出神经形态硬件能耗。',
        f'外部源训练累计{costs["external_source_training_worker_hours"]:.2f} worker小时；全正式worker占用截至汇总为{costs["all_formal_occupied_worker_accounting"]["worker_hours"]:.2f}小时，包含训练、目标适配、推断及加载。CPU预算为160 worker小时，每worker2线程；未测得GPU时延或神经形态能耗。',
        table(['轨道','方法','成本记录数(含等价复用)','batch1中位ms','目标更新参数数'],measured),
        '完整逐任务成本含一个联合模型与两个专用模型的参数/存储/两阶段耗时。原训练记录将连续batch的标签支持外包络误名为union；最终成本表从原始时间戳与实际采样索引重建每个标签支持并取并集，保留旧外包络字段用于审计。名义端点秒数、原始支持并集和重复抽样曝光分开报告。',
        '## 7. 尚需第三动物或新采集数据',
        '第三动物才能检验跨动物方向是否普遍；新采集且未被架构开发/历史评估使用的数据才能进行前瞻确认。跨日期CV不能代替独立动物样本。少样本修复无法唯一识别失配生理来源，固定容量结果也不能回答所有容量与数据量条件。',
        '## 可复核产物',
        '- protocol/：预登记、CPU授权修订、外部审查、独立训练合同。\n- manifests/与locks/：文件/QC/历史暴露/日期角色、执行清单与指纹。\n- runs/：逐任务日志、退出码、checkpoint、访问和实际采样记录。\n- predictions/与scores/：无真值预测、物理索引、原始支持、独立真值和重算指标。\n- tables/与figures/：逐会话结果、校正比较、诊断、成本与图。\n- report/COMPLETION_AUDIT.json：最终完成状态、逐项覆盖、哈希及独立重算检查。',
        '未运行、失败、不兼容、不可评分和证据不足是不同状态；不得把它们替换成零分或科学负结果。']
    path=root/'report/FINAL_REPORT.md'
    path.write_text('\n\n'.join(lines)+'\n')
    (root/'report/research_question_outcomes.json').write_text(json.dumps(outcomes,ensure_ascii=False,indent=2)+'\n')
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    print(render(parser.parse_args().root))
