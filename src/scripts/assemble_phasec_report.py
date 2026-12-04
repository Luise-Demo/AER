"""Assemble the requested report from sealed results, without model execution.

Protocol reports and scientific artifacts stay untouched. Each assembled report
is preserved as a new timestamped snapshot before updating the workspace report.
"""
from __future__ import annotations

import datetime as dt
import csv
import hashlib
import io
from src.body.utils import artifact_json as json
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[2]
BASE = WORK / 'outputs/reaching/phaseC'
ROOT = BASE / 'chronological'
NAME = 'INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md'


def load(root, name):
    return json.loads((root / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link(label, path):
    return f'[{label}]({path})'


def table(headers, rows):
    def cell(value):
        if value is None:
            return '—'
        if isinstance(value, (float, np.floating)):
            return '—' if not np.isfinite(value) else f'{value:.4f}'
        return str(value).replace('|', '/')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in rows])


def checked_protocol(root):
    end = load(root, 'FINAL_EVALUATION_COMPLETED.json')
    assert end['status'] == 'completed'
    assert sha(root / NAME) == end['report_sha256']
    assert sha(root / 'FINAL_MODEL_LOCK.json') == end['model_lock_sha256']


def scoped_far_table(root):
    """Name joined reference metrics explicitly, preserving every CSV value."""
    source = root / 'phaseC_far_session_results.csv'
    if not source.exists():
        return None
    renamed = {'pure_F_gain': 'OEF_pure_F_gain_reference',
               'frozen_pure_F_gain': 'Frozen_M6_pure_F_gain_reference'}
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        assert set(renamed).issubset(reader.fieldnames)
        fields = [renamed.get(key, key) for key in reader.fieldnames]
        rows = [{renamed.get(key, key): value for key, value in row.items()} for row in reader]
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue().encode()
    destinations = [root / 'phaseC_far_session_results_scoped.csv']
    if root.name == 'chronological':
        destinations.append(BASE / destinations[0].name)
    for destination in destinations:
        if destination.exists():
            assert destination.read_bytes() == content, f'Refuse to overwrite changed scoped table: {destination}'
        else:
            with destination.open('xb') as handle:
                handle.write(content)
    return destinations[0]


def main():
    checked_protocol(ROOT)
    scoped_far_table(ROOT)
    facts_name = ('phaseC_report_facts_strict.json'
                  if (ROOT / 'phaseC_report_facts_strict.json').exists()
                  else 'phaseC_report_facts.json')
    facts = load(ROOT, facts_name)
    assert facts['posthoc_acceptance']['status'] == 'passed'
    stats = load(ROOT, 'phaseC_statistics.json')
    summary = pd.read_csv(ROOT / 'phaseC_session_summary.csv')
    first = summary[summary.context_style == 'first']
    recovery = pd.read_csv(ROOT / 'phaseC_recovery_ratio_session_summary.csv')
    pure = pd.read_csv(ROOT / 'phaseC_pure_F_gain.csv')
    labels = {'Context-GRU-future-MH-dense-[0:4:384ms]': 'Context-GRU-future',
              'Global F correction (OE)': 'Shared F (same OE)'}
    display = lambda name: labels.get(name, name)

    def value(name, seconds, horizon, frame=first, col='mean_r2'):
        chosen = frame[(frame.method == name) & (frame.context_seconds == seconds) &
                       (frame.horizon_ms == horizon)]
        return float(chosen[col].mean())

    def metric_rows(seconds, frame=first):
        names = ['Frozen M6', 'Target-stat', 'Context-OE', 'Global F correction (OE)',
                 'Context-OE+F', 'Context-GRU-current',
                 'Context-GRU-future-MH-dense-[0:4:384ms]', 'Neural-only F-TTA 20 steps']
        return [[display(n), seconds] + [value(n, seconds, h, frame) for h in [0, 128, 256]] for n in names]

    def comparisons(rows):
        return table(['比较', 'context s', 'h ms', '配对 ΔR²', 'session bootstrap 95% CI', 'BH q', '更好 sessions'],
                     [[display(r['proposed']) + ' − ' + display(r['baseline']), r['context_seconds'],
                       r['horizon_ms'], r['mean_difference'],
                       '[' + ', '.join(f'{x:.4f}' for x in r['bootstrap_95ci']) + ']',
                       f"{r['bh_q']:.6g}", f"{round(r['fraction_better'] * r['n_sessions'])}/{r['n_sessions']}"] for r in rows])

    def figure(name, caption):
        return f'![{caption}]({BASE / name})\n\n{caption}'

    secondary = BASE / 'time_stratified'
    secondary_complete = (secondary / 'FINAL_EVALUATION_COMPLETED.json').exists()
    secondary_accepted = False
    if (secondary_complete and (secondary / 'PREDICTION_INTEGRITY_AUDIT.json').exists()
            and (secondary / 'phaseC_report_facts.json').exists()):
        secondary_accepted = (
            load(secondary, 'PREDICTION_INTEGRITY_AUDIT.json')['status'] == 'passed'
            and load(secondary, 'phaseC_report_facts.json')['posthoc_acceptance']['status'] == 'passed'
        )
    if secondary_complete:
        checked_protocol(secondary)
    status = ('两个协议已完成；详见下方验收记录。' if secondary_accepted else
              '主时间顺序协议已完成并通过预测与事后参考检查；时间分层协议尚未完成全部验收。整轮实验仍在进行。')

    parts = [f'# Indy Phase C — 无标签 context 的 O/E/F 适配实验\n\n{status}',
             '主结论：在固定 M6/OE 内，低维、依赖 context 的 F 校正能改善未来预测；但它没有建立相对 Context-GRU 的整体性能或参数优势。60 秒 context 时 OEF 的 current/128/256 ms R² 为 **0.1809/0.1109/0.0055**，对应 GRU 为 **0.3641/0.2832/0.0477**。系数跨 context 稳定，却没有准确对齐事后 oracle；均值表征失配下降，协方差失配没有同步改善。',
             '本文除明确标注外均为 chronological、FIRST-L-SECONDS context、12 个 meta-test sessions、3 seeds。随机 context 先在同 session/seed 内平均，再平均 seeds，最后 sessions 等权；first 与 random 不混合。统计单位是 session，不是时间点、context 或 seed。所有 R² 为两个物理速度分量的平均，完整 RMSE（mm/s）、Pearson 及逐次预测见机器表。',
             '## 1. 动机与设计审查',
             '总体问题合理：先确定短 context 的 O/E 是否超过同预算统计校准，再检验 F 相对 OE 的增量，最后与可比 Context-GRU 比较。设计审查修正了 meta-test gate、归一化预算、原始时间支持、O/E 与 latent context 的循环依赖、basis 泄漏和消融配对口径。' + link('设计审查记录', BASE / 'PHASEC_DESIGN_REVIEW.md') + ' 保留了运行前的决定。',
             '历史动机来自三个阶段：source M1 的 Pure F Gain 在 128/256 ms 为 0.1099/0.3827；Phase B 跨 target sessions 平均变为 −0.0336/−0.0841，正增益比例仅 30.6%/11.1%；Pre-Phase-C 三个 anchor 的函数空间 rank90 为 6/2/5，K4 的 oracle recovery 中位数约 0.89–0.98。后者使用了 37 个 target oracle 和近似的离散 bank 外实现，只能作为研究动机。本轮重新从 meta-train 学可调用函数基，不能把旧结果当作 held-out 验证。',
             '历史证据：' + ', '.join([link('Source F attribution', WORK / 'REACHING_GRU_CONSISTENCY_AND_F_ATTRIBUTION_REPORT.md'), link('Phase B', WORK / 'INDY_PHASEB_CROSS_SESSION_DRIFT_REPORT.md'), link('Pre-Phase-C', WORK / 'outputs/reaching/f_structural/REACHING_F_STRUCTURAL_STOCHASTIC_CHARACTERIZATION_REPORT.md')]) + '。六份审阅报告和 12 个 source checkpoint 的 hash 均在 provenance_audit.json 中。',
             '## 2. 数据、切分与防泄漏协议',
             '固定 source 为 indy_20160411_02。沿用 M1 的 96 个共同电极、4 ms 步长、28 ms causal spike counts、100 bins（400 ms）历史、50 ms behavior lag 和 16 维 latent。current 定义为 v(t+50 ms)，future 为 v(t+50 ms+h)。保持原 Phase A/B 预处理、模型定义与 source checkpoint 不变。',
             'chronological 的 source/meta-train/meta-val/meta-test/excluded 数量为 **1/15/7/12/2**。以下列出实际 ID 与日期；far 按预先固定的 source 时间距离阈值 242.5 天划分，near/far 各 6 个。',
             table(['session_id', '日期', '角色', '距离 source 天数', 'test 组'], [[r[k] for k in ['session_id', 'date', 'role', 'elapsed_days', 'test_distance_group']] for r in facts['split']]),
             '每个 target 的无标签 context 只取 train neural counts；meta-test query 取独立 test 时间段。保存的索引检查 count lookback、400 ms history、50 ms lag、最大 384 ms future 以及插值/差分余量。每个 context chunk 先丢弃 7 个计数边界 bins，再处理 99 个 latent warmup bins；4 秒 chunk 有 894 个有效 latent steps。非连续 chunks 不拼接动力学转移。',
             'C1 gate、rank_E、K、CF 特征与所有 checkpoint 选择只使用 meta-val；F oracle/basis 构建只使用开发侧数据，basis 的 state bank 限于 source+meta-train。C3 固定 O/E、E0、D0、F0 和 basis，只训练 Context-F。主模型 3 seeds，预设探索消融 seed0；当前解码用独立 GRU-current 比较，未来解码用 dense future GRU。',
             '本轮训练/basis/selection 的 held-out 约束不等于研究者从未看过测试数据：Phase B/Pre-Phase-C 已分析过这些日期。主预测全部封存后才拟合 meta-test supervised references，后者只用 target-train 标签拟合、target-validation 选 checkpoint，作为 analysis-only。主协议封存后才训练时间分层复现；两个协议不合并统计。',
             '## 3. Cx、Cz、CF 与执行配置',
             'reference 固定为 source-train 的 8×4 秒。Cx 编码 source-normalized neural chunks；Cz 先编码同样归一化后的 z0。宽度 32 的 temporal context encoder 按 chunk 编码后作样本数加权池化，将 target−reference 及其绝对值输入 head，并加入固定 source 单位下的均值/尺度差。固定 reference subtraction 仍可能保留 session 身份，不能数学上排除 lookup。',
             'O 使用 gate 在 source 和短 context 的均值/log-std 间插值。E 为共享低秩 U/V 加 context 系数的 residual latent adapter。推断 O/E 后重新编码 calibrated zE，CF 再比较 target/reference 的无标签 flow diagnostics。gain 特征包含 64/128/256 ms 的相对 latent rollout gain；full 另外加入位移幅度比、方向余弦和 decoder-sensitive 方向余弦。CF 的特征缩放只在 meta-train 拟合。',
             '函数形式为 F_c(z)=F0(z)+alpha_F×[平均修正(z)+Σ a_k B_k(z)]，F0 保持 z+0.004×MLP(16,32,16)，D0 为冻结的线性 decoder。函数输出 SVD 后通过 ridge=1e−6 蒸馏成可调用 affine basis；不是参数 PCA。K 与系数的坐标只在同一个 seed/basis 内比较。',
             'context 预算为精确的 5/15/30/60/120 秒，每个预算一个 first 和三个 random draws。random 的秒数是实际观察到的样本总时长，因片段间有空隙，其记录跨度可以超过该秒数；部署结论使用 first。主预算 30/60 秒在运行前固定。',
             '训练最多 50 epochs、patience=8，每 session 每 epoch 两个 episodes，AdamW lr=0.001、weight decay=1e−4、gradient clip=1；oracle 最多 35 epochs、patience=6。C3 未来行为目标对齐 128/256 ms，另含 0.1×64 ms；flow/coef/minimal/stability 权重为 0.1/0.01/1e−4/1e−4。C1 主要训练 current。Context-GRU future 的主适配目标相同，并另有 seed0 dense outer loss 对照。配置、实际早停与 checkpoint 见 ' + link('配置', WORK / 'configs/reaching/phaseC_context_adaptation.yaml') + ' 和 phaseC_training_runs.csv。',
             '正式执行全部使用 GPU。waiter 按 1800 秒检查可用性，2026-09-08 22:55（北京时间）在 GPU0 RTX A6000 空闲后启动；没有停止其他用户的作业。CPU 仅用于实现测试、独立数组审计和报告处理。',
             '## 4. O/E、Target-stat 与表征失配',
             'Target-stat 主对照使用同一个短 neural context，full target-train statistics 仅用于 C0/analysis references。60 秒 Target-stat 相对 Frozen 的 current/128/256 ms 平均恢复为 +0.1209/+0.0596/+0.0004 R²。OE 相对 Target-stat 的 current 增量在 30/60 秒为 +0.0405/+0.0401，BH q=0.004395/0.007324；128 ms 也得到支持，256 ms 的点估计略负且未获支持。因此“OE 稳定超过统计校准”仅适用于 current 和 128 ms。',
             'behavior-conditioned 诊断使用 8 个方向×3 个固定 source-train speed bins；每个共同 bin 至少 100 个样本，至少 12 个 bins 才可靠。216 条诊断全部可靠、各有 24 个 bins。下表为相同 seed/session/budget 权重的描述性平均。',
             table(['context s', '方法', '条件均值失配', '条件协方差失配'], [[r['context_seconds'], r['method'], r['behavior_conditioned_latent_mean_drift'], r['behavior_conditioned_latent_cov_drift']] for r in facts['representation_by_budget']]),
             '**均值失配改善，协方差失配没有改善。** 60 秒 OE 的条件均值失配降到 1.6613，但协方差失配 0.9925 高于 Target-stat 0.7441 和 Frozen 0.9223。不能将均值结果表述为整体 manifold geometry 已恢复，也不能把该事后行为分箱诊断当作无标签适配输入或因果 drift 分解。',
             '## 5. Meta-train-only F basis',
             '主协议只在 meta-val 选得 rank_E=4、K=4、gain features。K4 优先规则仅在距最优≤0.005 R² 时生效。下表展示 seed0、7 个 meta-val sessions；函数 RMSE 为平均值，recovery 为中位数。函数误差与 horizon 无关，重复列只是对应各自未来行为 recovery。',
             table(['K', 'h ms', 'mean function RMSE', 'median oracle recovery', '重建 R²', 'undefined/总数'], [[r['K'], r['horizon_ms'], r['function_rmse'], r['median_recovery'], r['mean_r2'], f"{r['undefined_recovery']}/{r['entries']}"] for r in facts['basis_seed0_meta_val']]),
             '128/256 ms 合并的 seed0 meta-val recovery 中位数为 K2 0.6574、K4 0.7070、K8 0.7422；K4 恢复多数 oracle benefit，但低于历史 all-session 诊断。K4−K8 的 mean reconstruction R² 为 −0.0037。匹配 full diagnostics 的 seed0 test 60 秒平均未来 R²（128/256 等权）为 K2 0.0572、K4 0.0672、K8 0.0667；不能据此声称统计等效，也没有根据 test 改选 K。',
             figure('C12_F_basis_reconstruction.png', 'C12：seed0 meta-validation；图左是 function RMSE 中位数，与上表的平均误差口径不同。128/256 ms 的函数误差曲线重叠。'),
             '## 6. Context-to-F 系数推断',
             '同一 seed 下，用每 session 的三个 random contexts 计算 within/between variance；与该 seed 的 posthoc canonical 60 秒 OE oracle coefficients 比较。60 秒结果如下。',
             table(['seed', 'between/(within+between)', 'oracle coefficient RMSE', 'mean component Pearson r'], [[r['seed'], r['simple_between_variance_ratio'], r['oracle_coefficient_rmse'], r['mean_component_correlation']] for r in facts['coefficient_60s']]),
             '一致性比值均值为 0.9854，但 oracle RMSE 均值为 1.2971，component correlation 在三个 seeds 为 −0.2215/0.1358/0.0443。**能输出有用修正，不等于准确恢复 oracle 系数。** 跨片段稳定也可能反映稳定的 session 特征，不能单独证明找到了真实 drift；gate 与 coefficient 可互相调节，oracle 还依赖其 canonical representation 条件。',
             figure('C9_F_coefficients_by_session.png', 'C9：seed0、60 秒 first context；纵向第 0–3 行是该固定 basis 的四个系数，颜色没有跨 seed 的统一物理含义。'),
             '## 7. Chronological 主结果与预设统计',
             table(['方法', 'context s', 'current R²', '128 ms R²', '256 ms R²'], metric_rows(30) + metric_rows(60)),
             '每个 session 先聚合 seeds，5000 次 session bootstrap 给平均配对差的 95% CI；Wilcoxon 双侧检验后统一对 18 个主比较做 BH。12 个 test sessions 来自 12 个不同日期，date-cluster sensitivity 也已保存。CI 与 Wilcoxon 针对不同统计量，不保证每一项作出相同判断。',
             comparisons(stats['comparisons']),
             'OEF−OE 的 current 差严格为 0：只改变 F rollout 不影响当前输出。相对 GRU，OEF 在 current 和 128 ms 明显落后，30 秒/256 ms 也落后；60 秒/256 ms 的 mean bootstrap CI 为负，但 Wilcoxon BH q=0.08224，不能把该项称作已达校正显著性或统计等效。',
             figure('C1_current_R2_context_budget.png', 'C1：current，OE/OEF/TTA 曲线重合。图中的曲线是 session 均值；推断性不确定性见上面的配对统计。'),
             figure('C2_future_R2_128_context_budget.png', 'C2：128 ms，Context-GRU 的整体优势明显。'),
             figure('C3_future_R2_256_context_budget.png', 'C3：256 ms，OEF 的增量为正但绝对预测仍弱。'),
             '## 8. F 增量、Pure F Gain 与共享 F 特异性',
             'OEF−OE 在 30/60 秒、128/256 ms 的四项预设未来比较均获支持，且每项 12/12 sessions 的平均增量为正。60 秒增量为 +0.023203/+0.051123 R²，均 BH q=0.00146484。它检验在同一个 OE 状态上替换 F 的价值。',
             'Pure F Gain 使用同一适配状态、同一 decoder 的 adapted F 与 identity rollout 配对；它与 OEF−OE（原 F0 rollout）不同。60 秒 128/256 ms 的平均 Pure F Gain 为 0.0240/0.0897，分别 9/12 与 11/12 sessions 为正；30 秒为 0.0199/0.0791，正增益 session 数相同。',
             '共享 F 对照在本轮任何 meta-test 访问前登记：固定相同 OE/basis，以相同 meta-train episodes 和 loss 学习全局 K 个系数与一个 gate，meta-val 选 checkpoint。它的 F 不依赖 context，O/E 仍依赖 context。以下四项补充比较单独 BH，不修改原 18 项主比较。',
             comparisons(stats['supplementary_global_F_control']),
             '四项均支持 context-specific F 超过共享校正，但 60 秒额外增益仅约 +0.0055/+0.0143 R²。它支持上下文条件化的预测修正，不证明 intrinsic、autonomous 或 causal dynamics。',
             figure('C4_pure_F_gain_context_budget.png', 'C4：128 ms 的 Pure F Gain；256 ms 的数值在本节和机器表中保留。'),
             figure('C7_OE_vs_OEF.png', 'C7：60 秒/128 ms，每点一个 test session；所有点高于对角线。'),
             '## 9. Context-GRU、F-TTA、参数与计算成本',
             '当前解码比较独立 Context-GRU-current，未来比较 dense-[0:4:384ms] backbone 的 Context-GRU-future。后者有 97 个 source future heads，但 Phase C 主适配 outer behavior loss 与 OEF 一致，另有 dense outer loss 消融。因此没有用较弱的稀疏 future backbone 代替它。',
             table(['方法', '冻结 base 参数', '新增共享学习参数', 'base+新增', 'target 学习输出数', '影响 current 的输出数'], [['OEF', 33314, 22651, 55965, 11, 6], ['GRU-current', 35458, 22559, 58017, 11, 11], ['GRU-future', 47938, 22559, 70497, 11, 11]]),
             '新增参数预算包含 O/E/F context heads 和已学习 basis，差异约 0.41%，在预设 5% 内；固定 base 的完整容量不相等。11 个 target 学习输出均另加 192 个经验 neural moments。OEF 的 5 个 F 输出不影响 current，因此 current-active 输出只有 6 个；这些是名义输出数，不是数学可辨识维数。预算说明不能用来事后否认 GRU 的优势。本轮也没有匹配总离线计算：OEF 额外训练 meta-train oracle 与构建 basis。',
             '下表是同一 GPU 上 60 秒 first context、36 个 session×seed 条件的适配耗时中位数。TTA 合计包含 neural-only optimization 和随后参数推断；不包含采集 context 的 60 秒，也不包含整段 test query 推断。',
             table(['方法', 'context 推断 s', 'TTA 优化 s', '合计 s'], [[display(r['method']), r['context_inference_seconds'], r['tta_optimization_seconds'], r['total_context_adaptation_seconds']] for r in facts['timing_60s_first_medians']]),
             'OEF 相对 20 步 TTA 约快 11.3 倍，相对 1 步 TTA 约快 1.24 倍；但相对 Context-GRU 约慢 6.4 倍。60 秒 OEF 的 128/256 ms R² 为 0.1109/0.0055，20 步 TTA 为 0.1098/0.0022，差值仅作描述，未做新的优越性或等效性检验。',
             '60 秒 context 的 dense arithmetic FLOPs 估计：OE 1.722G、OEF 4.775G、GRU 0.389G；排除 pointwise/head/bias 操作，非完整 profiler 结果。计时是本次实现/设备的测量，不能替代跨硬件 benchmark，也不包含 OEF 的离线 oracle/basis 成本。',
             figure('C8_OEF_vs_context_GRU.png', 'C8：60 秒/128 ms，每点一个 session；OEF 仅 1/12 sessions 高于 future GRU。'),
             '## 10. Context 预算与恢复率',
             'ARR=(R²_adapt−R²_frozen)/(R²_full-supervised-M6−R²_frozen)。分母≤0.01 时 undefined；负数与大于 1 的比例保留。先在 session/seed 内平均有效 random draws，再平均 seeds，最后对有效 sessions 等权。supervised reference 是诊断参考，不保证是所有模型的数学上界。',
             table(['context s', 'OEF current R²', '128 ms R²', '256 ms R²', 'ARR current', 'ARR 128', 'ARR 256'], [[s] + [value('Context-OE+F', s, h) for h in [0, 128, 256]] + [value('Context-OE+F', s, h, recovery[recovery.context_style == 'first'], 'ARR') for h in [0, 128, 256]] for s in [5, 15, 30, 60, 120]]),
             '30/60 秒主预算的 OEF ARR 均无 undefined seed×session 条目（每个 horizon 0/36）。120 秒相对 60 秒的 128 ms R² 增加 0.0056，属于描述性小幅收益；没有据此变更主预算或宣布收益饱和。',
             'FUtilityRecovery=(PureFGain_adapt−PureFGain_frozen)/(PureFGain_oracle−PureFGain_frozen)，相同的 0.01 分母门槛适用。其 oracle 固定在 canonical 60 秒 random OE，所以跨预算/first context 的比值只是带该参考条件的诊断，不能称为严格预算匹配的 oracle recovery。',
             figure('C5_ARR_context_budget.png', 'C5：128 ms 的 ARR，排除 undefined 比值后按 session 等权。'),
             figure('C6_per_session_recovery.png', 'C6：60 秒/128 ms，每条线一个 test session；完整 session ID 与数值见 phaseC_session_summary.csv。'),
             '## 11. 预定义 far sessions',
             'far 为距离 source 超过 242.5 天的六个 sessions。60 秒 first context 的结果如下；此处按距离分组作描述，不增加新的显著性主张。',
             table(['far 方法', 'current R²', '128 ms R²', '256 ms R²'], [[display(n)] + [next((r['mean_r2'] for r in facts['near_far_60s'] if r['test_distance_group'] == 'far' and r['method'] == n and r['horizon_ms'] == h), np.nan) for h in [0, 128, 256]] for n in ['Frozen M6', 'Target-stat', 'Context-OE', 'Context-OE+F', 'Context-GRU-current', 'Context-GRU-future-MH-dense-[0:4:384ms]']]),
             'far OEF 的 128/256 ms Pure F Gain 平均为 +0.0192/+0.0577，ARR current/128/256 为 0.2124/0.1991/0.2565。因此 F utility 在 far 组平均恢复，但 256 ms 绝对 R² 仍为 −0.0076，且 GRU 更强。',
             '表格口径提示：自动生成的 phaseC_far_session_results.csv 将 OEF 的 pure_F_gain 作为 session/context/horizon 参考合并到各方法行；该列不能当作 GRU 或其他方法自身的 Pure F Gain。' + link('标明参考方法的辅助表', ROOT / 'phaseC_far_session_results_scoped.csv') + ' 将这两列命名为 OEF_pure_F_gain_reference 和 Frozen_M6_pure_F_gain_reference，所有数值与原表一致。本报告仅在 OEF 行解读 OEF 增益，各方法性能比较使用其自身 mean_r2。',
             figure('C11_far_session_performance.png', 'C11：60 秒/128 ms 的 near/far 组均值；GRU 的数值比较见本节表格。'),
             '## 12. 预设消融与稳定性',
             '下面所有行均为 seed0、60 秒 first context、相同 query 的 session 平均，不能与三 seed 主均值直接作消融差。O/E/F、OF/EF、全部 gates=1、K、CF 特征、full affine F 和无稳定性正则均为预先指定。',
             table(['seed0 方法', 'current R²', '128 ms R²', '256 ms R²'], [[display(r['method']), r['0'], r['128'], r['256']] for r in facts['ablations_seed0_60s']]),
             'O-only 与 Target-stat 很接近，E-only 较弱，OE 高于单独 O/E；这与模块的预测作用一致，不能解读为真实漂移组成比例。F-only 保留学习过的 context features，关闭 O/E，并使用对应的训练 basis；OF/EF 也各自拟合匹配表示的 basis。',
             'K2/K4/K8 比较统一使用 full diagnostics，K4 对应表中 OEF diagnostics full。full−none 在 128/256 ms 为 +0.00663/+0.00592；主模型 gain 特征是在 meta-val 选出的，不能看到 test 后换成 full。full affine F 有 272 个系数且不含低维 oracle-coefficient 蒸馏项，只是容量参考，不能当成纯 K 消融。',
             'learned gates−all-one 在 128/256 ms 为 +0.00354/−0.00407，方向混合。这一消融同时改变 O/E/F gates 及相应 basis，不能单独识别 alpha_F 的帮助。图中 gate 表示适配使用程度，不是 observation/representation/dynamics drift 百分比。',
             figure('C10_gate_usage_by_session.png', 'C10：seed0、60 秒 first context；纵向第 0/1/2 行分别为 alpha_O/alpha_E/alpha_F。'),
             '稳定性测试在 seed0、60 秒 first context 的配对初始 latent 上加入相同 sigma=0.01 扰动，使用每 session 的 256 个 query 子集。其 R² 与整段 test 主结果不可直接混比。',
             table(['方法', 'h ms', 'sensitivity', 'clean R²', 'noisy R²', 'R² drop'], [[r['method'], r['horizon_ms'], r['sensitivity'], r['clean_r2'], r['perturbed_r2'], r['r2_drop']] for r in facts['stability']]),
             '平均 sensitivity 为 1.2098（有正则）与 1.2099（无正则）；最大绝对扰动 R² drop 约 0.004787/0.004790。差异极小，本轮没有证据支持正则显著减少 catastrophic rollout failure，当前小扰动测试也不能排除其他扰动或更长时距的失败。',
             '## 13. Synthetic 与其他可选轨道',
             '未运行 optional synthetic ground-truth mechanism study、C4 joint adaptation 或 Loco extension，配置中明确关闭。没有 synthetic 因果真值或独立动物复现，因此不主张正确分解真实 O/E/F 漂移，也不把 Indy 的重复 sessions 外推为动物总体结论。',
             '## 14. 失败、负迁移与解释边界',
             '主 30/60 秒×current/128/256 ms 的 72 个 session 条件中，OEF 有 6 个低于 Frozen，涉及 3 个 sessions。以下保留所有失败，包含很小的负差值。',
             table(['session', '组', 'context s', 'h ms', 'Frozen R²', 'OE R²', 'OEF R²', 'OEF−Frozen'], [[r['session_id'], r['test_distance_group'], r['context_seconds'], r['horizon_ms'], r['Frozen M6'], r['Context-OE'], r['Context-OE+F'], r['oef_minus_frozen']] for r in facts['negative_vs_frozen']]),
             '其中 5/6 条件属于 far，但该比例是事后描述，不能据此锁定失效的漂移类型。indy_20170124_01 在两个预算的 current 与 128 ms 均失败；60 秒的 gates 为 O=0.853/E=0.208/F=0.691，E gate 有所关闭，仍未避免负迁移。该 session 的条件均值/R² 等表现应作为后续新数据研究的问题，不能在本 test 上追加调参。',
             '所有主 future 条件的 OEF−OE session 均值仍为正；所以“低于 Frozen”不能改写成“F 相对 OE 引起负迁移”。原 negative_adaptation_gate_diagnostics.csv 的分组是 negative_vs_oe，在此全为 False，不能拿它宣称 gate 成功识别了低于 Frozen 的失败。',
             table(['60 秒 nonpositive Pure F Gain session', 'h ms', 'Pure F Gain'], [[r['session_id'], r['horizon_ms'], r['pure_F_gain']] for r in facts['nonpositive_pure_F_sessions_60s']]),
             '其他关键失败是：OEF current/128 ms 明显低于 GRU；256 ms OEF 平均 R² 仅约 0.0055；oracle coefficient agreement 很弱；条件协方差失配未恢复；门控和小扰动稳定性消融没有提供明确优势。稳定系数不等于无 session-ID memorization，chronological holdout 才是主要保护，仍限于同一动物和已被历史研究分析过的数据。',
             '## 15. 对显式 F 的结论与下一阶段',
             '**保留 F 作为可检验的预测校正模块有价值；本轮不足以给出优于直接 Context-GRU 的整体方案。** 在 M6/OE 系统内，F 相对 OE 和共享 F 的未来增益得到支持，并且一次参数推断比本次 neural F-TTA 更快。这些支持 context-conditioned low-dimensional predictive-flow adaptation；它们不证明更好的 intrinsic dynamics，也没有带来 GRU 之上的性能、名义 target DOF 或在线速度优势。',
             '下一阶段优先检查 representation/state adapter 与其 objective，而不是先扩大 F basis：当前解码差距很大，而 F rollout 不影响 current；同时需研究为什么有用的 context F 系数与 oracle 不对齐。冻结 backbone/readout 和 current-active DOF 的差异也可能影响结果，因此这是研究优先级而非因果归因。K4/K8 的现有点估计没有显示扩大 K 是首要解法。后续方案必须在新的 held-out 数据上选择与验证，不能继续利用本轮 meta-test 改选方法。']

    parts += ['## 时间分层复现实验（单独报告）']
    if secondary_complete:
        second_summary = pd.read_csv(secondary / 'phaseC_session_summary.csv')
        second_first = second_summary[second_summary.context_style == 'first']
        second_stats = load(secondary, 'phaseC_statistics.json')
        choice = load(secondary, 'C3_selection.json')
        second_parameters = pd.read_csv(secondary / 'phaseC_parameter_accounting.csv')
        parameter_columns = ['method', 'frozen_base_parameters',
                             'learned_shared_adaptation_parameters',
                             'total_base_plus_adaptation_parameters',
                             'nominal_target_learned_outputs',
                             'current_active_target_learned_outputs']
        basis_preferences = []
        for seed, basis_root in sorted(choice['basis_roots'].items()):
            diagnostic = load(Path(basis_root), 'basis_selection.json')
            basis_preferences.append([seed, diagnostic['selected_K'], choice['selected_K']] +
                                     [diagnostic['scores'][str(k)] for k in [2, 4, 8]])
        parts += [f"时间分层 source/train/val/test/excluded=1/26/4/4/2；选定 rank_E={choice['selected_rank_E']}、K={choice['selected_K']}、CF features={choice['selected_features']}，选择仅使用其 meta-val。该协议与 chronological 存在数据重叠，属于不同切分的敏感性分析，不是独立动物复现。",
                  'K 与 CF features 在 seed0 验证集上选择后固定用于其他 seeds。各 seed 自身的 basis 验证偏好可能不同；下表保留这种变化，不能声称每个 seed 都独立选择了正式 K。',
                  table(['seed', '该 seed 的诊断偏好 K', '固定正式 K', 'K2 val R²', 'K4 val R²', 'K8 val R²'], basis_preferences),
                  table(['方法', 'context s', 'current R²', '128 ms R²', '256 ms R²'], metric_rows(30, second_first) + metric_rows(60, second_first)),
                  '该切分的主要方向与 chronological 一致。30/60 秒下，OE 的 current 与 128 ms 均在 4/4 sessions 超过 Target-stat；256 ms 仅为 2/4，均值差接近零。OEF 相对 OE 的四项 future 比较均为 4/4 sessions 正增量；60 秒的 128/256 ms 配对增量为 +0.033900/+0.063358 R²。OEF 相对共享 F 的四项比较也均为 4/4 正增量，60 秒为 +0.004824/+0.006110 R²。',
                  'OEF 在 30/60 秒、current/128/256 ms 的六项 GRU 比较中均低于对应 GRU，均为 0/4 sessions 更好。60 秒 OEF 的 current/128/256 ms R² 为 0.247969/0.164321/0.054181，对应 GRU 为 0.355004/0.282588/0.138873，配对差为 −0.107036/−0.118268/−0.084691。F 在固定 OE 内有正增量，整体 GRU 差距仍然存在于点估计和 session 方向上。',
                  '上述 OE/OEF/GRU 方向一致的主比较 BH q=0.160714，共享 F 四项补充比较 q=0.125，均未达到预定 0.05 门槛。均值 bootstrap 区间与 Wilcoxon/BH 的检验口径不同；不以区间未跨零替代预定显著性判断，n=4 时区间本身也需谨慎解读。全部 240 个条件中，OE、OEF、共享 F 与 20 步 F-TTA 的 current R² 最大差为 0。' + link('预测验收后的主比较与不变性核对', secondary / 'phaseC_main_comparison_preview.json'),
                  '次级协议参数表由实际检查点独立核对，三 seeds 数量一致；下表列 seed0。匹配口径仍是新增共享参数和名义 target 学习输出，不包括冻结 base 的容量差异。OEF 的 F 输出不影响 current，因而 current-active 输出数少于 GRU；这些数量不能解释为可辨识的自由度。另有 192 个经验神经统计量。' + link('完整参数表', secondary / 'phaseC_parameter_accounting.csv'),
                  table(['方法', '冻结 base 参数', '新增共享学习参数', 'base+新增', 'target 学习输出数', '影响 current 的输出数'],
                        second_parameters.loc[second_parameters.seed == 0, parameter_columns].values.tolist()),
                  comparisons(second_stats['comparisons']),
                  comparisons(second_stats['supplementary_global_F_control']),
                  '只有 4 个 test sessions；精确双侧 Wilcoxon 的最小非零 p 为 0.125，BH 后更不可能达到 0.05。因此该协议的统计功效很低，非显著不能解读为等效，也不能单独否定主协议。完整独立图表、诊断和原始报告见 ' + link('time_stratified 报告', secondary / NAME) + '。']
        if secondary_accepted:
            second_facts = load(secondary, 'phaseC_report_facts.json')
            second_pure = pd.read_csv(secondary / 'phaseC_pure_F_gain.csv')
            second_pure = second_pure[second_pure.context_style == 'first']
            second_pure_sessions = second_pure.groupby(
                ['session_id', 'context_seconds', 'horizon_ms'], as_index=False
            )[['pure_F_gain', 'FUtilityRecovery']].mean()
            second_recovery = pd.read_csv(secondary / 'phaseC_recovery_ratio_session_summary.csv')
            second_recovery = second_recovery[second_recovery.context_style == 'first']
            budget_rows, utility_rows = [], []
            for seconds in [5, 15, 30, 60, 120]:
                chosen_pure = second_pure_sessions[second_pure_sessions.context_seconds == seconds]
                budget_rows.append([seconds] +
                    [value('Context-OE+F', seconds, h, second_first) for h in [0, 128, 256]] +
                    [float(chosen_pure[chosen_pure.horizon_ms == h].pure_F_gain.mean()) for h in [128, 256]] +
                    [value('Context-OE+F', seconds, h, second_recovery, 'ARR') for h in [128, 256]])
            for h in [128, 256]:
                raw = second_pure[(second_pure.context_seconds == 60) & (second_pure.horizon_ms == h)]
                sessions = second_pure_sessions[(second_pure_sessions.context_seconds == 60) &
                                                (second_pure_sessions.horizon_ms == h)]
                utility_rows.append([h, float(sessions.FUtilityRecovery.mean()),
                                     f"{raw.FUtilityRecovery.isna().sum()}/{len(raw)}",
                                     f"{sessions.FUtilityRecovery.notna().sum()}/{len(sessions)}",
                                     f"{sessions.pure_F_gain.gt(0).sum()}/{len(sessions)}"])
            parts += [
                '次级 context-budget 与恢复率诊断如下，均为 first context、先在 session 内平均 seeds，再对 sessions 等权。',
                table(['context s', 'current R²', '128 ms R²', '256 ms R²',
                       '128 ms Pure F Gain', '256 ms Pure F Gain', '128 ms ARR', '256 ms ARR'], budget_rows),
                '该切分没有显示 context 越长越好的单调关系：120 秒 OEF 的 current/128/256 ms R² 均低于 60 秒，分别为 0.2356/0.1478/0.0411。128 ms Pure F Gain 在 5/15 秒为负，60 秒也仅 2/4 sessions 为正；256 ms 为 3/4。以上是预设预算的描述性比较，不据此事后改变 30/60 秒主分析或选择预算。Pure F Gain 的基线是同一适配表示下的 identity rollout，区别于 OEF−OE 的增量。',
                table(['60 秒 h ms', 'session 等权 FUtilityRecovery', 'undefined seed×session',
                       '有定义的 sessions', 'Pure F Gain 正值 sessions'], utility_rows),
                'FUtilityRecovery 先在同 session 内平均有效 seeds，避免 undefined 条目改变 session 权重；它仍使用 canonical 60 秒随机 context 的 OE-oracle reference，不是严格 context 匹配的上限。完整 ARR 分母与 undefined 标记保留在机器表中。',
                '条件表征诊断的 72/72 行均满足可靠性阈值，均有 24/24 个行为 bins。60 秒结果如下；这些行为条件化分析只在最终预测后使用标签。',
                table(['方法', '条件均值失配', '条件协方差失配'],
                      [[r['method'], r['behavior_conditioned_latent_mean_drift'],
                        r['behavior_conditioned_latent_cov_drift']]
                       for r in second_facts['representation_by_budget'] if r['context_seconds'] == 60]),
                'OE 的条件均值失配低于 Frozen 和 Target-stat。协方差失配相对 Frozen 略降（0.8305→0.8088），但仍高于 Target-stat（0.6876）；这保留了均值恢复与协方差恢复的区别，不能外推为完整流形几何或 intrinsic dynamics 恢复。',
                table(['seed，60 秒', 'between/(within+between)', 'oracle coefficient RMSE', 'mean component r'],
                      [[r['seed'], r['simple_between_variance_ratio'], r['oracle_coefficient_rmse'],
                        r['mean_component_correlation']] for r in second_facts['coefficient_60s']]),
                '三个 seed 的系数一致性比均高于 0.99，但 oracle coefficient correlation 为 0.0605/−0.2292/0.2923，RMSE 为 1.1572/2.0410/1.9139。稳定的 context code 仍不足以证明准确恢复 oracle 校正，更不构成真实漂移机制的识别。',
                '次级 24 个主要 session×预算×时距条件中，有 6 个低于 Frozen，全部来自 indy_20170124_01，覆盖两个预算的三个时距。该 session 在主协议中也出现失败；两个协议存在数据重叠，因此这种持续失败是待研究的 session 个例。',
                table(['session', 'context s', 'h ms', 'Frozen R²', 'OE R²', 'OEF R²', 'OEF−Frozen'],
                      [[r['session_id'], r['context_seconds'], r['horizon_ms'], r['Frozen M6'],
                        r['Context-OE'], r['Context-OE+F'], r['oef_minus_frozen']]
                       for r in second_facts['negative_vs_frozen']]),
                '其 60 秒平均 gates 为 O=0.7767/E=0.2733/F=0.6813，未避免上述负迁移；gate 表的 negative_vs_oe 分组仍全为 False。即便 F 相对 OE 有正增量，整体 OEF 仍可能低于 Frozen。',
                '次级消融表统一为 seed0、60 秒 first context、session 平均；不能与三 seed 主均值直接作消融差。',
                table(['seed0 方法', 'current R²', '128 ms R²', '256 ms R²'],
                      [[display(r['method']), r['0'], r['128'], r['256']]
                       for r in second_facts['ablations_seed0_60s']]),
                'K 比较使用匹配的 full diagnostics：K4 对应 OEF diagnostics full。K8 的 test 点估计略高，但保留 meta-val 选择的 K4，且未进行等效性检验。全部 gates=1 的 128/256 ms 点估计均高于 learned gates；该对照同时改变 O/E/F gates 及匹配 basis，不能单独归因于 alpha_F。full affine F 仍是含 272 个系数、不同蒸馏条件的容量参考。各项结果均不用于重选最终模型。',
                table(['K，meta-val seed0', 'h ms', 'mean function RMSE', 'median oracle recovery'],
                      [[r['K'], r['horizon_ms'], r['function_rmse'], r['median_recovery']]
                       for r in second_facts['basis_seed0_meta_val']]),
                '重建误差随 K 增大而下降，oracle recovery 中位数并不单调。上表的 function RMSE 是均值，C12 绘图采用中位数；K 选择使用预定的未来 R² 与容差规则。',
                '同一 sigma=0.01 初始 latent 扰动、seed0、每 session 256-query 子集的稳定性结果如下；子集 R² 不与全 query 主表直接比较。',
                table(['方法', 'h ms', 'sensitivity', 'clean R²', 'noisy R²', 'R² drop'],
                      [[r['method'], r['horizon_ms'], r['sensitivity'], r['clean_r2'],
                        r['perturbed_r2'], r['r2_drop']] for r in second_facts['stability']]),
                '有/无稳定性正则的最大绝对 R² drop 均约 0.002829，差异极小，本轮没有支持其防止 catastrophic rollout failure 的证据。',
                table(['60 秒方法', 'context 推断 s', 'TTA 优化 s', '适配总耗时 s'],
                      [[display(r['method']), r['context_inference_seconds'], r['tta_optimization_seconds'],
                        r['total_context_adaptation_seconds']] for r in second_facts['timing_60s_first_medians']]),
                '次级 OEF 适配耗时中位数为 0.0782 秒，20 步 TTA 为 0.6749 秒，current/future GRU 为 0.0125/0.0157 秒。该实现中 OEF 比 20 步 TTA 快、比 GRU 慢；计时不含 context 获取、query 预测或离线训练，也不作为两协议跨运行负载的速度比较。',
                '次级图注：C4/C5/C6/C7/C8/C11 聚焦 128 ms；C9/C10 为 seed0，C9 的第 0–3 行是四个 basis 系数，C10 第 0/1/2 行分别为 O/E/F gates。C11 按 elapsed days 展示四个 held-out interpolation sessions；请求第 43 节的 near/far 分组只用于主 chronological 协议。' + link('两协议逐图核对记录', BASE / 'FIGURE_REVIEW.json') + '。',
            ]
    else:
        parts += ['该协议已经在正式 GPU 队列中启动，目前仍在训练/评估；在其结果封存前不填写数值或判断成功。固定切分为 source/train/val/test/excluded=1/26/4/4/2，见 ' + link('时间分层切分', BASE / 'phaseC_session_split_time_stratified.csv') + '。只有 4 个 test sessions，精确双侧 Wilcoxon 的最小 p 为 0.125；最终解释须保留低功效限制。']

    utility = pure[(pure.context_style == 'first') & (pure.context_seconds == 60) & pure.horizon_ms.isin([128, 256])]
    utility_session = utility.groupby(['session_id', 'horizon_ms']).FUtilityRecovery.mean().reset_index()
    parts += ['## 交付与验收记录',
              '主协议：C0 覆盖 105 个 session×seed 记录，2100 次 R² reference 比较最大误差 2.426e−8（门槛 2e−6）；37 项实现测试及 4 项独立审计器测试通过，真实 GPU smoke 验证了冻结 source gradients 与 RNG 恢复。720 个正式 context 条件、14880 个预测 npz、55200 行指标通过独立 hash/数组/物理量/CSV 重算检查，最大 R² 差 3.353e−14。',
              '主预测封存于 2026-09-08T21:19:57.204173Z；事后参考目录最早文件时间为 21:20:10.201673Z。36 组 posthoc 参考、144 个 best checkpoints、612 行指标均通过完整性、analysis-only 与共同 query 数检查；900 个 posthoc 文件的 mtime 均晚于主预测。文件时间与锁定代码的调用顺序/guard 相互佐证；session_access.jsonl 没有每条访问的时间戳，不能声称有逐访问时间证明。',
              '12 张主图已经人工逐张检查，并按原 hash 复制到 Phase C 根目录；C4/C5/C7/C8/C11 主图聚焦 128 ms，其他时距由对应机器表和本文提供。协议原始报告及其 completion hash 保留；本文只做结果整理，不改变锁定科学代码、模型、选择或预测。',
              'F utility recovery 的 60 秒 session 等权均值（先平均有效 seeds）为 ' + ', '.join(f'{int(h)} ms: {v:.4f}' for h, v in utility_session.groupby('horizon_ms').FUtilityRecovery.mean().items()) + '；128/256 ms 的 undefined seed×session entries 为 3/36、0/36。仅将其作为 canonical reference 条件下的诊断，不能与绝对 Pure F Gain 混同。',
              '证据入口：' + ', '.join(link(label, path) for label, path in [('全部输出', BASE), ('配置', WORK / 'configs/reaching/phaseC_context_adaptation.yaml'), ('原始 provenance', BASE / 'provenance_audit.json'), ('预测审计', ROOT / 'PREDICTION_INTEGRITY_AUDIT.json'), ('leakage audit', ROOT / 'PHASEC_LEAKAGE_AUDIT.json'), ('posthoc 与报告数据核对', ROOT / facts_name), ('18 项主统计及 4 项补充统计', ROOT / 'phaseC_statistics.json'), ('验收清单', BASE / 'PHASEC_COMPLETION_AUDIT.md')]) + '。']
    if secondary_accepted:
        accepted = load(secondary, 'PREDICTION_INTEGRITY_AUDIT.json')
        posthoc = load(secondary, 'phaseC_report_facts.json')['posthoc_acceptance']
        parts += [f"次级协议：{accepted['conditions']} 个 context 条件、{accepted['prediction_files']} 份预测、{accepted['metric_rows']} 行指标通过独立审计，最大 R² 重算误差 {accepted['maximum_r2_absolute_difference']:.3e}。主预测封存于 {posthoc['main_completed_at']}；{posthoc['posthoc_groups']} 组事后参考、{posthoc['best_checkpoints']} 个 best checkpoints、{posthoc['metric_rows']} 行 analysis-only 指标通过完整性与共同 query 核对。最早事后文件 mtime 为 {posthoc['earliest_posthoc_mtime']}，全部事后文件均晚于主预测封存。12 张次级图、原始报告与机器表单独保留。",
                  '次级证据：' + ', '.join(link(label, secondary / name) for label, name in [
                      ('预测审计', 'PREDICTION_INTEGRITY_AUDIT.json'),
                      ('泄漏审计', 'PHASEC_LEAKAGE_AUDIT.json'),
                      ('事后参考核对', 'phaseC_report_facts.json'),
                      ('参数审计', 'PARAMETER_ACCOUNTING_AUDIT.json')]) + '。']
    parts += ['## 对请求中 37 个问题的直接回答']
    answers = [
        'chronological meta-train/val/test 为 **15/7/12** sessions，另有 1 个固定 source 与 2 个排除 sessions。',
        '是。本次 meta-test 未参与 F basis learning、训练或选择；未载入旧 all-session basis。但这些日期有历史研究暴露。',
        '60 秒 Target-stat 相对 Frozen 恢复 current/128/256 ms **+0.1209/+0.0596/+0.0004 R²**；其绝对 R² 为 0.1408/0.0660/−0.0394。',
        'current 与 128 ms 在 30/60 秒均得到支持；256 ms 没有。不能不加时距限定地说全面稳定超过。',
        '降低了条件均值失配；60 秒 2.1737→1.6613，比 Target-stat 1.7456 更低。但条件协方差失配 0.9925 高于 Frozen 0.9223 和 Target-stat 0.7441，不能宣称整体几何恢复。',
        '在严格 meta-val 的 seed0 128/256 ms 合并中位数上，K4 恢复约 **70.7%** 的 oracle benefit；它支持多数恢复，未达到旧 all-session 分析的约 0.89–0.98。',
        '没有看到 K4 明显的 test 点估计劣势：匹配 full diagnostics 的 seed0 平均未来 R² 为 K4 0.0672、K8 0.0667。但 K4 的 meta-val 重建低约 0.0037 R²，且没有等效性检验，不能宣布等效。',
        '可以推断有用修正，不能声称准确恢复 oracle coefficients。60 秒 oracle RMSE 均值 **1.2971**，三个 seed 的 component r 为 **−0.2215/0.1358/0.0443**。',
        '同 session 的 random context 系数较稳定；60 秒 between/(within+between) 均值 **0.9854**。稳定不等于机制正确或排除 session identity。',
        '探索性 seed0 对照中，full diagnostics 相对 Cx+Cz 在 60 秒 128/256 ms 增加 **0.00663/0.00592 R²**；未作为新的 confirmatory 检验。',
        '不能单独确认 alpha_F 的帮助。learned-all-one gates 的 128/256 ms 差为 **+0.00354/−0.00407**，且同时改变 O/E/F gates 与 basis。',
        '是。30/60 秒、128/256 ms 四项 future 比较均支持 OEF>OE，均为 **12/12 sessions** 正增量；current 差严格为 0。',
        '平均重新为正。60 秒 Pure F Gain 128/256 ms 为 **0.0240/0.0897**，并非每个 session 都为正。',
        '**9/12** sessions（60 秒 first，先平均 seeds）。',
        '**11/12** sessions（60 秒 first，先平均 seeds）。',
        'far 组平均有恢复：128/256 ms Pure F Gain 为 **0.0192/0.0577**；但 256 ms R² 仍为 **−0.0076**，不表示所有远期 session 恢复。',
        '60 秒 current R² 为 **0.1809**。',
        '60 秒 128 ms R² 为 **0.1109**。',
        '60 秒 256 ms R² 为 **0.0055**，绝对预测较弱。',
        '60 秒 ARR current/128/256 ms 为 **0.2752/0.2294/0.2478**，这三个主条件均无 undefined seed×session entries。',
        '30 秒 current/128/256 ms R² 为 **0.1748/0.1045/0.0002**，ARR 为 **0.2647/0.2133/0.2135**。',
        '60 秒 current/128/256 ms R² 为 **0.1809/0.1109/0.0055**，ARR 为 **0.2752/0.2294/0.2478**。',
        '120 秒仍有小幅点估计收益；128 ms R² 为 **0.1165**，比 60 秒高 **0.0056**。没有检验其显著额外收益或等效饱和。',
        '没有。OEF 在 current 和 128 ms 明显低于对应 Context-GRU；256 ms 点估计也较低，60 秒该项 BH q=0.08224，不能据此称为等效。',
        '本轮 R² 并不相当；名义 target 学习输出均为 **11**，另加 **192** 个 empirical moments，因此没有该口径下的 DOF 优势。OEF 仅 6 个输出影响 current。',
        '相对本次 gradient F-TTA 实现，在线适配更快：OEF **0.0563 s**，20 步 TTA **0.6385 s**（约 11.3 倍），1 步 TTA **0.0698 s**；但 GRU 约 **0.0088 s**，更快。离线训练成本不在此计时内。',
        '有。主条件中 **6/72** 个 session×budget×horizon 低于 Frozen，涉及 **3** 个 sessions，全部保留。',
        '失败发生在 indy_20161207_02、indy_20170123_02、indy_20170124_01，5/6 条件在 far；主要是未来预测，以及最后一个 session 的 current。样本少且是事后描述，不能认定某种真实 drift 类型。',
        '没有证据证明 gates 成功关闭了不必要适配。最突出失败 session 的 E gate 约 0.208，但负迁移仍存在；F gate 约 0.691，且 F 相对 OE 的增量仍为正。',
        '本轮没有支持。配对小扰动 sensitivity 为 **1.2098 vs 1.2099**，变化极小；测试范围也不足以覆盖所有 catastrophic failures。',
        '已支持的优势是固定 OE 内的未来预测增量、可单独检验的模块诊断，以及相对本次 TTA 的在线耗时；没有建立相对 GRU 的整体性能、context 效率、名义参数效率或速度优势。',
        '不足以从整体实用性能回答“为什么不直接使用 GRU”；本轮 GRU 在主要结果更强且在线更快。',
        '**明确否定整体优越性的结论，并保留机制解释的不确定性。** 本轮不应包装为 O/E/F 全面优于 GRU。',
        '在单只 Indy、固定 source/M6/OE 与本次 held-out 协议内，支持 **context-conditioned low-dimensional predictive-flow adaptation**；OEF−OE 及 OEF−shared F 均为正并通过各自预设统计。不能升格为内禀或因果动力学发现。',
        '关键 positive result 是四项主 future 比较均在 12/12 sessions 有 F 增量，同时共享 F 对照支持额外的 context-specific 收益。60 秒 OEF−OE 为 **+0.0232/+0.0511 R²**。',
        '最大 failure mode 是整体性能仍显著落后 Context-GRU，尤其 current/128 ms；此外 256 ms 绝对 R² 很低，oracle 系数恢复不准确。F 的主 future 增量本身是成功的，不能错误归为“F 增量没有成立”。',
        '优先检查 **representation/state adapter 及 objective**，并研究有用 F 修正与 oracle 系数不对齐的原因；不是先盲目增大 F basis 或依靠 gate。current 差距不能由 F-only rollout 解决。所有新选择必须使用新的 held-out 数据。',
    ]
    assert len(answers) == 37
    parts += [f'{i}. {answer}' for i, answer in enumerate(answers, 1)]
    output = '\n\n'.join(parts) + '\n'
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    snapshots = BASE / 'reporting'
    snapshots.mkdir(exist_ok=True)
    destination = WORK / NAME
    if destination.exists():
        old = destination.read_bytes()
        archive = snapshots / f'previous_workspace_report_{sha(destination)[:16]}.md'
        if not archive.exists():
            archive.write_bytes(old)
    snapshot = snapshots / f'assembled_report_{stamp}.md'
    with snapshot.open('x') as handle:
        handle.write(output)
    destination.write_text(output)
    checked_protocol(ROOT)
    if secondary_complete:
        checked_protocol(secondary)
    print(json.dumps({'status': 'report_assembled', 'secondary_complete': secondary_complete,
                      'secondary_accepted': secondary_accepted, 'report': str(destination),
                      'snapshot': str(snapshot), 'report_sha256': sha(destination),
                      'numbered_answers': len(answers)}, indent=2))


if __name__ == '__main__':
    main()
