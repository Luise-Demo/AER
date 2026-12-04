"""Assemble the reviewed scientific synthesis only after both final cohorts are audited."""
from pathlib import Path
import re
from src.body.data.reaching_phasec import read_json, digest, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.scripts.audit_reaching_phasec1_completion import FIGURES


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    numerical = read_json(root / 'FINAL_TRANSFER_NUMERICAL_VERIFICATION.json')
    if numerical['status'] != 'passed' or any(v['status'] != 'passed' for v in numerical['cohorts'].values()):
        raise RuntimeError('Both final cohorts must pass the independent numerical audit')
    for name in ('RETROSPECTIVE_STATISTICS.json', 'LOCO_CONFIRMATORY_STATISTICS.json'):
        if read_json(root / name)['status'] != 'completed':
            raise RuntimeError('Complete final cohort statistics required')
    text = (root / 'PHASEC1_REPORT_DEVELOPMENT_DRAFT.md').read_text()
    start = text.index('**结果草稿')
    stop = text.index('\n\n## 设计判断', start)
    text = text[:start] + (
        '本阶段已完成设计审查、代码实现、Part A/B/C、12 个旧 meta-test sessions 与 7 个本地保留 Loco sessions 的三-seed GPU 评估。'
        '正式最终评估于北京时间 2026-09-11 00:11:57 完成，随后两个队列的全部预测均通过独立数值核验。\n\n'
        '**主要结果：** E1 在 Indy development 与回顾集缩小并超过了原 current GRU 的 state 表现；显式 F 相对 F0 有 future 增益，'
        '但 Indy 上未建立 Context-F 对 Shared-F 的可靠额外优势。Cross-horizon 结果不支持更好的 compositional generalization。'
        '在保留 Loco 上，main Context-F 相对 F0/Shared-F/匹配 GRU 减少了预测错误，但 7/7 sessions 的绝对 R² 仍为负，不能称为成功跨动物迁移。'
        '开发、此前已暴露的回顾数据与本地保留 Loco 分开统计，下面直接回答全部 40 个问题。'
    ) + text[stop:]

    def answer(number: int, body: str) -> None:
        nonlocal text
        pattern = rf'(^### {number}\.[^\n]*\n\n).*?(?=^### \d+\.|^## |\Z)'
        text, count = re.subn(pattern, lambda m: m.group(1)+body+'\n\n', text, flags=re.MULTILINE|re.DOTALL)
        if count != 1:
            raise AssertionError(f'Missing unique research question {number}')

    answer(24, 'Development first60 s 为 .444127，first30 s 为约 .4124；F 改动保持 current 输出在数值容差内一致。'
        '独立列出的旧 meta-test first60 s 为 .4218。Loco first60 s 均值为 −38.0756、中位数 −.7897，7/7 sessions 为负；'
        '不能把 Indy 的 current 改善推广成跨动物成功。')
    answer(26, 'Development old OE→GRU-current gap 为 .161349；E1 关闭比例为 1.2499，CI [1.1085,1.3755]。'
        'E1−GRU-current=+.040327，CI [.014601,.067191]，q=.038672，8/11 sessions 改善。'
        '回顾集 first60 s 的相应差为 +.0577，CI [.0312,.0843]，q=.0137，11/12 改善；它此前已暴露，仍不是新独立确认。'
        'Loco 没有复现 current gap closure：E1−GRU-current 的中位数差为 −.0189，均值 −5.4967，q=.1736。')
    answer(31, '主要 development 比较支持：60 s/128 ms 增益 +.0188，CI [.0072,.0329]，q=.0117，10/11 正增量；'
        '256 ms +.0662，CI [.0397,.0981]，q=.0078，11/11 改善，30-s 对应比较也通过 BH。'
        '回顾集在 256 ms 的 30/60-s 增益 +.0824/+ .0850，均 q=.0024、12/12 改善；128-ms q=.0950/.0597，未通过 BH。'
        'Loco main 在两个 context budgets 与 128/256 ms 均为 7/7 相对 F0 改善，q=.0223；但这是负 R² 之间的改善。'
        '因此 F 的附加价值依数据队列、时距和参照定义解释，不能写成处处稳定成功。')
    answer(32, '保持 F0 不变时，development first60 s 的 E1 state 相对 old-OE state 使 Pure F Gain 增加 .0470/.0770'
        '（128/256 ms），CI [.0212,.0734]/[.0252,.1293]，q=.0195/.0247；30-s state-only 比较未通过 BH。'
        'E1+Context-F 本身的 development Pure F Gain 为 .0626/.2207，q=.0430/.0117。'
        '回顾集为 .0697/.1739，均 q=.0091、11/12 为正。Loco 虽有正的平均 Pure F Gain，只有 5/7 为正且 q=.1458；'
        '不能把相对 F0 的 7/7 改善替代相对 persistence 的检验。未重训 old-OE+Context-F，E×F 交互机制仍未被唯一识别。')
    answer(33, '结果依队列不同。Development 的四个 Context−Shared 区间均跨零、q 约 .86–.90；回顾集 60-s'
        ' 128/256-ms 差 −.0001/+ .0028，q=.3131/.0684，也未建立额外优势。'
        'Loco main 则在 30/60 s×128/256 ms 全部 7/7 改善、q=.0223；60-s 中位数配对增量为 .0528/.0802，'
        '平均增量 2.3597/3.9572 受低方差 session 强烈影响。这个相对优势必须保留，但不等于绝对跨动物解码成功。')
    answer(35, '本次可选 constrained refinement 未运行，附加价值未知。Gate 消融不能代替 joint refinement：'
        'development 的四个 gate−ungated primary 区间均跨零；Loco 在 256 ms 的 gate 反而降低性能。'
        '这些结果都不能解释为 joint refinement 的效果。')
    answer(36, '不支持更好的 compositional generalization。Cross 仅用 64/128-ms adaptation supervision；'
        'development 的 24 个 held-horizon 比较未有 BH 优势，并有 384-ms 尾部退化。'
        '回顾集 60-s/384 ms 相对预算匹配 GRU 低 .1168，CI [−.2626,−.0349]，q=.0029，12/12 sessions 更低；'
        '192 ms 也低 .0322（q=.0033）。Loco 的 cross 比较同样没有在事前固定的 24 项 BH family 中建立优势，'
        '60-s/384-ms Context-F mean R² 达 −118.7441。Source pretraining 曾见 future horizons，结论范围仍只是 adaptation-level holdout。')
    answer(37, '需要区分 current、future 和队列。Development E1 current 比原 GRU 高 .0403；回顾集高 .0577，'
        '但 Loco 未建立这种 current 优势。Development main future128 相对 11-output/预算匹配 GRU 为 −.0240/−.0249，'
        '均 q=.0260；256-ms 差 −.0178/−.0182，不能因 q>.05 就宣称等价。'
        '回顾集 60-s Context-F future128/256=.2494/.0354，预算匹配 GRU=.2709/.0482，两项差的区间均跨零；'
        '30-s/256-ms Context-F 低 .0234（q=.0163）。Loco main 的 future 相对 GRU 改善通过 BH，'
        '但 Context-F 128/256-ms 的中位数 R² 仍为 −.4862/−.3739、7/7 为负。因此没有一个全局“超过 GRU”或“已等价”的结论。')
    answer(38, 'Indy 上 current gap 已关闭，剩余差距主要表现为 128–256-ms future mapping 和 cross 远时距外推。'
        'Loco 则连 current 的绝对预测也失败，显示跨动物 state/readout 接口的外推问题。'
        '数值结果能定位失败出现在哪个预测环节，不能唯一归因于 F 矩阵、current-only E 的未来信息、D0、GRU multi-head 容量'
        '或生理单元对应关系；没有完整正交的因果控制。Shared-F 还可能补偿新 E 对固定 F0 接口的共同改变，而非直接揭示真实 dynamics drift。')
    answer(39, '实际获得：相对 F0 的 future 增益；在同一 E/context/z/D 下独立比较 transition 与 persistence；'
        'F 改动不影响 current 的模块性；main 只增加 2 个 transition outputs；以及定位远时距和跨动物失败的诊断能力。'
        'Loco 还显示 main Context-F 减少相对 Shared-F/GRU 的错误，但绝对预测不成功。未获得普适性能优越、'
        '更好的 held-horizon compositionality 或更低 context-compute 成本：main E+F 总 outputs=8、shared=27,416，'
        '60-s context inference 约 .0413 s，匹配 GRU 约 .00931 s。结构化分解不等于真实 observation/dynamics drift 的正确因果分离。')
    answer(40, '值得保留显式 F correction 作为结构化未来预测与诊断模块，因为它有可重复的相对 F0 增益，'
        '并在本地保留 Loco 上减轻了相对错误。但当前不足以把“普适替代 GRU、成功跨动物迁移或更强 compositionality”作为主方法结论。'
        '本轮较强结果是 Indy 的 E1 state 改善和显式 correction 的受条件限制的 future 价值；Context-specific 的额外优势在 Indy 未确立，'
        '在 Loco 的相对比较成立但伴随整体负 R²。若主方法目标是通用解码精度，仍需要新的独立数据与对应机制控制。'
        '本次最终结果未反向修改模型、K、gate、checkpoint 或数据纳入标准。')
    text = text.replace('## 完整旧 meta-test 的回顾结果预览', '## 最终回顾评估：12 个此前已暴露的 sessions')
    text = text.replace('新阶段未重现旧 Phase C 的 context-specific F 优势',
                        '本阶段 Indy 队列未重现旧 Phase C 的 context-specific F 优势')
    text = text.replace('正式拟合、预测和表征提取均在 tmux 下使用 GPU，CPU 仅用于合同测试和保存预测的统计。',
        '正式神经网络拟合、预测和表征提取均在 tmux 下使用 GPU；CPU 用于合同测试、函数空间数值分解、参数/数值审计和保存预测的统计。')
    text = text.replace('当前表格完成了输入哈希核验，最终逐条预测数值审计仍在整个 GPU campaign 完成后统一执行。',
        '全部 6,624 个预测文件、35,424 个指标已通过独立数值审计，最大 R² 误差 5.32907e-14。')
    text += '''
## 最终 Loco 评估：7 个本地保留 sessions

7 个文件全部匹配原 M1 001–096 通道 registry，采样约 250 Hz，记录长度约 1,781–3,199 s；没有补通道或按性能重映射。使用同一最终锁、fold3 与三个 seeds，只从 neural context 推断条件参数，不在 Loco 行为上训练、选择或拟合 normalization。三个已有 NeuroBench 记录的 Loco sessions 不属于本队列。下面是 first60 s，完整 30-s/random-context 结果保留在原始表中。

| 方法/时距 | session mean R² | session median R² | 正 R² sessions | 平均 RMSE（mm/s） |
| --- | ---: | ---: | ---: | ---: |
| E1 current | −38.0756 | −.7897 | 0/7 | 34.9728 |
| Main Context-F 128 ms | −21.3432 | −.4862 | 0/7 | 32.2787 |
| Main Context-F 256 ms | −19.9529 | −.3739 | 0/7 | 30.7310 |
| Main Context-F 384 ms | −15.4804 | −.3152 | 0/7 | 29.1288 |

Main Context-F 相对 F0、Shared-F 和两个匹配 GRUs 的 primary future 比较有 BH 支持。60 s 相对 F0 的 128/256-ms 平均增量为 +6.8757/+10.7331，中位数为 +.2965/+.5402，q=.0223、7/7 改善；相对 Shared-F 的平均增量 +2.3597/+3.9572，中位数 +.0528/+.0802，同样 q=.0223、7/7 改善。相对 budget-matched GRU 的平均增量 +30.3799/+44.5976，中位数 +.4830/+.4301，也为 q=.0223、7/7 改善。完整置信区间、中位数、Wilcoxon、date-cluster 敏感性与 30-s 结果见独立 Loco statistics。

这些相对增益并非绝对成功。`loco_20170216_02` 的 128-ms test velocity 标准差仅约 3.9056/1.1210 mm/s（x/y），而 main Context-F RMSE 为 23.4177 mm/s，产生 R²=−145.8938；该 session 强烈影响均值。其他六个 sessions 的 R² 仍为 −.3167 至 −1.0675，所以失败不只是单个异常值造成。没有删除或重加权任何 session；额外保存物理单位 RMSE、目标方差和 session 中位数，作为预定 primary 统计之外的描述性解释。

Pure F Gain 相对同状态 persistence 在 Loco 仅 5/7 为正且未通过 BH（q=.1458）；不能拿相对 F0 的显著增益替代这一不同问题。Gate 在 256 ms 反而降低性能，30/60-s gate−ungated q=.03125、7/7 更低，仍保留原 ungated primary。Cross track 没有建立 BH-corrected held-horizon 优势，384-ms 退化明显。

这是本地保留、模型事前锁定的单动物跨动物 transfer 轨道，并非多动物总体效果；电极槽位相同不代表同一神经元，工作区外既往暴露无法由本地日志排除。相对减错是有效观察，成功跨动物解码或真实 drift 因果分离不成立。

## 最终数值验收与执行记录

最终锁时间为 2026-09-10 11:03:10 UTC，SHA256 为 `ccbc422afb4e5fe4d9b55d157a1bb99d3c4d4eaa3a34caa1a0ec5fd51bcf9a95`。11:04、11:34 的 GPU 检查均繁忙；12:04:08 检测 GPU 0 为 0%/14 MiB/无 compute process 后启动。16:11:57 UTC 正常退出，共约 4 小时 8 分钟，包含全部 baseline/时距/context 的穷举评估、缓存、哈希与 I/O。GPU 运行期间没有再次查询空闲状态；主要等待阶段的日志查询间隔逐步从 20 分钟延长至 45 分钟。

最终独立审计核对 10,488 个保存的 GPU prediction files、56,088 个指标和 1,888 条最终访问记录。回顾集最大 R² 差异 5.32907e-14，Loco 为 4.00178e-11；context/query、horizon、current 对齐、session/seed 覆盖、scope、模型锁与汇总表均通过。最终 7 个 Loco 的纳入标准在读数据之前冻结，数据读取在最终锁之后。所有 14 张要求图表均经可视审阅，14 个 canonical bundles 的严格 validator 均通过。

CPU contracts 覆盖冻结 backbone、输出预算/梯度路径、神经 context 不含行为标签、source-only probes、跨时距监督限制、最终访问锁及通道唯一映射。真实 CUDA smoke 与完整 GPU 运行均通过；独立数值核验进一步从预测重算指标，未仅依赖完成标记。原五份 prerequisite reports 及锁定的源模型哈希保留，旧 Phase C 报告未改动。

没有运行禁止的 from-scratch joint E/F；可选 constrained refinement 与 multi-readout 标记为未运行，相关优势未建立。所有负结果、异常 session、未入围设置与已解决工程错误日志均保留。最终结论不依赖删除失败结果或改变最终数据使用边界。
'''

    def link(name: str) -> str:
        return f'[{name}]({root / name})'

    text += '\n## 报告、图表与复现入口\n\n'
    for title, names in (
        ('设计与实现', ['PHASEC1_DESIGN_REVIEW.md', 'CONTEXT_GRU_IMPLEMENTATION_AUDIT.md', 'E_ADAPTER_OPERATOR_AUDIT.md',
                        'PART_C_EXECUTION_PROTOCOL.md', 'FINAL_EVALUATION_PROTOCOL.md', 'ROLLING_ROLE_OVERLAP_NOTE.md']),
        ('详细结果', ['CONTEXT_GRU_ADVANTAGE_REPORT.md', 'ENCODER_ADAPTER_V2_REPORT.md', 'EXPLICIT_F_REINTEGRATION_REPORT.md',
                    'FINAL_TRANSFER_REPORT.md', 'RETROSPECTIVE_STATISTICS.json', 'LOCO_CONFIRMATORY_STATISTICS.json']),
        ('表格与成本', ['e_adapter_v2_runs.csv', 'e_v2_F_basis_reconstruction.csv', 'e_v2_context_F_runs.csv',
                    'e_v2_pure_F_gain.csv', 'cross_horizon_generalization.csv', 'retrospective_old_metatest.csv',
                    'loco_reserved_confirmatory.csv', 'E_ADAPTER_PARAMETER_ACCOUNTING.csv',
                    'PHASEC1_F_PARAMETER_AND_COMPUTE_ACCOUNTING.csv', 'LOCO_TRANSFER_QUALITY_DIAGNOSTIC.csv']),
        ('数值证据', ['PART_C_NUMERICAL_VERIFICATION.json', 'FINAL_TRANSFER_NUMERICAL_VERIFICATION.json',
                    'RETROSPECTIVE_MODEL_LOCK.json', 'LOCO_COMPATIBILITY.json'])):
        text += f'**{title}：** '+ '、'.join(link(n) for n in names)+'。\n\n'
    text += '**全部 14 张图：**\n\n' + '\n'.join(f'- {link(n)}' for n in FIGURES)+'\n\n'
    project = root.parents[2]
    code = ['configs/reaching/phaseC1_encoder_adapter.yaml', 'configs/reaching/phaseC1_part_b.yaml',
        'configs/reaching/phaseC1_part_c.yaml', 'src/body/models/reaching_phasec1_gru.py',
        'src/body/models/reaching_phasec1_encoder.py', 'src/body/models/reaching_phasec1_flow.py',
        'src/body/trainers/run_reaching_phasec1_part_a.py', 'src/body/trainers/run_reaching_phasec1_part_b.py',
        'src/body/trainers/run_reaching_phasec1_basis.py', 'src/body/trainers/run_reaching_phasec1_contextf.py',
        'src/body/evaluation/run_reaching_phasec1_final_transfer.py', 'src/scripts/audit_reaching_phasec1_final_transfer.py',
        'src/scripts/audit_reaching_phasec1_completion.py']
    text += '**本次独立代码入口：**\n\n'+'\n'.join(f'- [{p}]({project / p})' for p in code)+'\n\n'
    text += '模型文件实现真实适配路径与预算，训练入口落实顺序冻结和数据边界，评估/审计入口负责最终锁、成对预测和指标重算。'
    text += '旧实验模块作为冻结依赖复用；本轮无需安装依赖或重构无关代码。\n'
    path = root / 'PHASEC1_CONTEXT_GRU_AND_ENCODER_ADAPTER_REPORT.md'
    path.write_text(text.replace('+ .', '+.'))
    write_json(root / 'FINAL_REPORT_ASSEMBLY.json', dict(at=timestamp(), report_sha256=digest(path),
        inputs={str(root / n): digest(root / n) for n in ('PHASEC1_REPORT_DEVELOPMENT_DRAFT.md',
            'RETROSPECTIVE_STATISTICS.json', 'LOCO_CONFIRMATORY_STATISTICS.json',
            'FINAL_TRANSFER_NUMERICAL_VERIFICATION.json', 'LOCO_TRANSFER_QUALITY_SUMMARY.json')},
        requires_final_claim_review=True))
    print(f'Final report assembled: {path}', flush=True)


if __name__ == '__main__':
    main()
