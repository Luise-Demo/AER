"""Assemble the reviewed narrative and audited tables into the requested final report."""
from pathlib import Path
import re
from src.body.data.reaching_phasec import read_json


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    for marker in ['CONTEXT_DURATION_INDEPENDENT_VERIFICATION.json',
                   'RETROSPECTIVE_INDEPENDENT_VERIFICATION.json', 'RETROSPECTIVE_CURRENT_STATISTICS.json']:
        assert read_json(root/marker)['status'] == 'passed'
    report = (root/'PHASEC2_REPORT_DRAFT.md').read_text()
    replacements = {
        '状态：报告草稿；等待预先登记的context时长敏感性、旧meta-test回顾评估及最终审计。以下development结果已经独立审计。':
        '状态：全部必做实验与分阶段独立核验已完成，2026-09-13。最终完整性验收记录为 `PHASEC2_COMPLETED.json`。Optional joint与Loco按事前登记未运行。',
        '本研究支持两项不同结论：AER提高current预测，匹配AER时M6 source与更高context adaptivity相关；但这并不自动保留冻结F0的未来预测能力。重新学习的Context-F修复了F0，相对匹配no-F模型却没有建立优势，256ms由LDF ContextHead占优。':
        '最稳定的结果是AER提高current预测，而递归F没有超过匹配的直接未来预测模型。M6 source在development的匹配AER对照中具有优势，但旧12会话未延续该优势。更好的current state也没有保留冻结F0的未来能力：Context-F能修复F0，却不优于匹配no-F；开发集256ms与旧会话128/256ms均偏向LDF ContextHead并通过各自登记族的BH检验。',
        '所有路径384ms平均R²仍为负': 'Development所有主路径384ms平均R²仍为负',
        '后续只能标记 **previously exposed / non-confirmatory**': '本次回顾评估只能标记 **previously exposed / non-confirmatory**',
        '待已登记的5/15/120s分析和锁定后旧12会话结果完成后补入；不得据此重选模型。Optional Loco和joint均按登记未运行，`optional_loco_transfer.csv`明确记录not_run，不伪造观测值。':
        '''5/15/120s first敏感性已完成693个预测文件的独立核验，最大指标重算差7.20e-14。三个时长都在训练的30/60s之外，模型没有再拟合。Current随上下文延长提高，但全部5种时长下LDF ContextHead在128/256ms的均值都高于Context-F；这里只作描述性检查，不新增显著性族。

最终model/design lock于2026-09-13 06:47:06 UTC形成，随后06:47:14在空闲GPU 0开始旧12会话一次回顾预测，07:18:45结束；独立核验于07:21:58完成2592个文件，最大指标差8.49e-14。仅fold3、3个seeds、30/60s first与random，包含已锁定24输出current上界。未重训、未重新选择AER/K、未使用这些会话作development决策。

旧会话60s AER相对E1仍有提升：M3+.09045、M6+.06433，均q=.000977。M6−M3 AER为−.00786，CI[−.02355,.00862]、q=.6914、5/12为正；没有延续开发集来源优势，也未满足±.01等价。因此不能将开发集M6优势写成跨时段稳定事实。24相对12的current均值只增加M3约.0010、M6约.0054，仅作锁定容量的描述性回顾。

旧会话Context-F−F0为+.16284/+.48298，均q=.001172、12/12为正；Context-F−Shared-F仅+.00004/−.00055，CI[−.00046,.00059]/[−.00146,.00045]，两者都满足预定±.01实用等价。这支持该回顾范围下context相对shared修正的额外预测作用很小。Context-F−匹配LDF为−.02828/−.03291，q=.004883/.001953；未来结构比较偏向LDF。所有旧会话统计均为 **previously exposed / non-confirmatory**，不与11个development sessions合并，不升级为确认性证据。

Optional Loco和joint均按登记未运行，`optional_loco_transfer.csv`明确记录not_run，不伪造观测值。完整敏感性与回顾数值见文末表格。''',
        '25. **M6优势多稳定：**': '25. **M6优势多稳定（development）：**',
        '结果先平均3个seeds，不能当33个独立样本或声称每seed都成立。':
        '结果先平均3个seeds，不能当33个独立样本或声称每seed都成立。旧12会话60s差值转为−.00786、q=.6914，来源优势没有跨时段延续。',
        '大幅F0修复不能全归于session context。':
        '大幅F0修复不能全归于session context。旧12会话的Context-F−Shared-F在两个horizon均满足±.01实用等价。',
        'q=.0716未达预定标准。':
        'q=.0716未达预定标准。旧12会话则在128/256ms都支持LDF优势，q=.004883/.001953，仍是非确认性回顾。',
        'AER解释大部分current提升，匹配AER下还有M6 source关联优势；冻结F0在该state上失配':
        'AER解释大部分current提升，development的M6 source关联优势未在旧12会话延续；冻结F0在该state上失配',
    }
    for before, after in replacements.items():
        assert before in report, before
        report = report.replace(before, after)
    report += '\n' + (root/'FINAL_REPORT_TABLES.md').read_text()
    report += '''
## 实现与验证交付

新增C.2专用配置、AER位置/共享代码/预算实现、独立LDF源模型及匹配future heads、行为oracle/function basis、GPU等待与分阶段运行、独立审计和报告统计模块。核心入口为[Part A](/home/liudemao/work project/src/body/trainers/run_reaching_phasec2_part_a.py)、[AER](/home/liudemao/work project/src/body/trainers/run_reaching_phasec2_aer_followup.py)、[Future](/home/liudemao/work project/src/body/trainers/run_reaching_phasec2_future.py)；模型实现见[AER模型](/home/liudemao/work project/src/body/models/reaching_phasec2_aer.py)与[Future模型](/home/liudemao/work project/src/body/models/reaching_phasec2_future.py)。修改用于分离source训练、encoder适配和显式F贡献，并落实冻结、预算和数据边界。

验证包含预先完成的CPU约束/梯度/选择/统计测试、实际GPU路径检查、保存预测的独立float64指标重算、上下文与query/truth重构、source/adapter/basis冻结校验及11幅图实际审阅。未来阶段13项CPU测试通过；训练与数值审计的完整证明文件保留。跨执行h0舍入差异通过独立GPU复现和v2审计解决，没有重训来掩盖差异。完整性验收另检查40问顺序、所有必需表/图、12会话/3seeds/24输出覆盖、模型哈希和旧会话访问时间。

主要局限仍为单动物Indy、非严格嵌套的开发选择、已暴露的旧测试集、学习预算之外的经验moments、有限source/objective/oracle匹配，以及缺少静态/交换AER代码和joint控制。它们限制科学归因与外推，不由更小p值消除。来源审查、训练参数、详细成本和阶段日志均保存在本目录，最终审阅见 `FINAL_REPORT_REVIEW.md`。
'''
    # Resolve artifacts to usable absolute links while preserving ordinary scientific notation.
    report = re.sub(r'`([A-Za-z0-9_]+\.(?:csv|json|md|png))`',
        lambda m: f'[{m[1]}]({root/m[1]})', report)
    for filename in sorted({p.name for p in root.glob('*.png')} | {'FINAL_REPORT_REVIEW.md'}):
        report = re.sub(r'(?<![\w/\[\\])' + re.escape(filename) + r'(?![\w\]])',
                        f'[{filename}]({root/filename})', report)
    assert [int(x) for x in re.findall(r'^(\d+)\.\s+',report,re.M)] == list(range(1,41))
    assert '待已登记' not in report and '报告草稿' not in report
    (root/'PHASEC2_M3_M6_AND_AER_REPORT.md').write_text(report)
    print('Final report assembled with all40 answers and audited development/retrospective tables.',flush=True)


if __name__ == '__main__':
    main()
