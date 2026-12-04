"""Separate retrospective and reserved-animal session statistics after the final lock."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.evaluation.report_reaching_phasec1_part_c import markdown_table
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


def final_comparisons(summary: pd.DataFrame, scope: str) -> dict[str, list[dict]]:
    groups = {'primary': [], 'pure_F': [], 'gate_secondary': [], 'cross_horizon': []}
    for seconds in (30, 60):
        for track in ('main', 'cross'):
            horizons = (0, 128, 256) if track == 'main' else (192, 256, 384)
            for h in horizons:
                subset = summary[(summary.context_seconds == seconds) & (summary.context_style == 'first')
                    & (summary.horizon_ms == h) & summary.track.isin([track, 'baseline'])]
                if h == 0:
                    comparisons = [('primary', 'E_v2_F0', ref) for ref in ('old_oe', 'gru_current_full_11')]
                else:
                    family = 'primary' if track == 'main' else 'cross_horizon'
                    comparisons = [(family, 'E_v2_context', ref) for ref in
                        ('E_v2_F0', 'E_v2_shared', f'gru_{track}_finite_11', f'gru_{track}_finite_matched')]
                    if track == 'main':
                        comparisons += [('pure_F', method, 'E_v2_identity') for method in ('E_v2_F0', 'E_v2_context')]
                        comparisons += [('gate_secondary', 'E_v2_gate', 'E_v2_context')]
                for family, a, b in comparisons:
                    result = paired_stats(subset[subset.method == a], subset[subset.method == b])
                    result['inference_scope'] = scope
                    if result['n_sessions'] < 3:
                        result.update(evidence='insufficient_groups_for_inference', ci_low=float('nan'),
                            ci_high=float('nan'), date_cluster_ci_low=float('nan'), date_cluster_ci_high=float('nan'),
                            wilcoxon_p=float('nan'))
                    groups[family].append(dict(track=track, context_seconds=seconds, horizon_ms=h,
                                               method_a=a, method_b=b, **result))
    for records in groups.values():
        add_bh(records)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='outputs/reaching/phaseC1_encoder_adapter')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if read_json(root / 'FINAL_TRANSFER_COMPLETED.json')['status'] != 'completed':
        raise RuntimeError('The frozen retrospective/Loco campaign must finish first')
    lock = read_json(root / 'RETROSPECTIVE_MODEL_LOCK.json')
    verify_hashes(lock['artifact_hashes'])
    definitions = [('previously_exposed_non_confirmatory', 'retrospective_old_metatest.csv',
                    'RETROSPECTIVE_STATISTICS.json', '旧 meta-test：此前已暴露，不构成新独立确认'),
                   ('locally_reserved_cross_animal_confirmatory_transfer', 'loco_reserved_confirmatory.csv',
                    'LOCO_CONFIRMATORY_STATISTICS.json', '本地保留 Loco：跨动物冻结模型验证')]
    report = '# Final locked transfer evaluations\n\n所有模型在本次数据读取前冻结，使用按日期选择的 fold3 和三个 seeds。'
    report += '旧 meta-test、Loco 与 development 结果分别统计，未将最终结果用于任何模型选择。\n\n'
    artifacts = []
    for scope, filename, statistics_file, title in definitions:
        marker = read_json(root / 'final_transfer' / scope / 'COMPLETED.json')
        if marker['lock_sha256'] != digest(root / 'RETROSPECTIVE_MODEL_LOCK.json'):
            raise RuntimeError('Final cohort lock mismatch')
        verify_hashes(marker['artifact_hashes'])
        report += f'## {title}\n\n'
        if marker['status'] == 'not_evaluable':
            compatibility = read_json(root / 'LOCO_COMPATIBILITY.json')
            rows = [{key: row.get(key, '') for key in ('session_id', 'compatible', 'reason')}
                    for row in compatibility['sessions']]
            report += '没有文件满足未改动的数据合同。具体兼容性证据如下；不能据此评价模型性能。\n\n'
            report += markdown_table(pd.DataFrame(rows), ['session_id', 'compatible', 'reason'])+'\n\n'
            write_json(root / statistics_file, dict(status='not_evaluable', sessions=0, compatibility=rows,
                                                   inference_scope=scope))
            artifacts.append(root / statistics_file)
            continue
        raw = pd.read_csv(root / filename)
        if set(raw.evaluation_scope) != {scope} or set(raw.seed) != {0, 1, 2}:
            raise RuntimeError('Wrong scope or seed coverage in final evaluation')
        summary = session_means(raw, dimensions=('track', 'method', 'context_seconds', 'context_style', 'horizon_ms'))
        if set(summary.seed_count) != {3}:
            raise RuntimeError('Every final session/method requires all three seeds')
        if set(summary.session_id) != set(marker['sessions']):
            raise RuntimeError('Final session coverage differs from the completed campaign')
        summary_path = root / filename.replace('.csv', '_session_summary.csv')
        summary.to_csv(summary_path, index=False)
        statistics = final_comparisons(summary, scope)
        write_json(root / statistics_file, json_finite(dict(status='completed', at=timestamp(),
            sessions=len(marker['sessions']), scope=scope, comparisons=statistics,
            BH_families='primary_current_and_future_20; pure_F_8; gate_secondary_4; cross_24',
            paired_unit='session; random repeats then seeds averaged within session',
            final_lock_sha256=digest(root / 'RETROSPECTIVE_MODEL_LOCK.json'))))
        means = summary[(summary.context_style == 'first') & summary.horizon_ms.isin([0, 128, 256, 384])].groupby(
            ['track', 'method', 'context_seconds', 'horizon_ms'], as_index=False).mean_r2.mean()
        report += f'本队列包含 {len(marker["sessions"])} 个 sessions，先在 session 内平均 seeds。以下为首段 context；随机 context 结果保存在完整表中。\n\n'
        report += markdown_table(means, list(means.columns))+'\n\n'
        columns = ['track', 'method_a', 'method_b', 'context_seconds', 'horizon_ms',
                   'mean_delta', 'median_delta', 'ci_low', 'ci_high', 'bh_q', 'fraction_improved']
        for family, records in statistics.items():
            frame = pd.DataFrame(records)
            if 'bh_q' not in frame:
                frame['bh_q'] = np.nan
            report += f'### {family}\n\n'+markdown_table(frame, columns)+'\n\n'
        artifacts += [root / statistics_file, summary_path]
    report += '## 解释限制\n\n旧 meta-test 已在前期研究中查看，所有比较仍是回顾性而非新独立确认。'
    report += 'Loco 的本地保留依据不能排除工作区外既往使用；跨动物电极槽位相同也不等于同一神经元。'
    report += '不能把 session 数当作动物样本量，不能将 rollout 结构或性能差异直接解释为真实 dynamics 或 drift 因果分离。'
    report += '置信区间以完整 session 为单位，并另存按日期重采样的敏感性结果。\n'
    path = root / 'FINAL_TRANSFER_REPORT.md'
    path.write_text(report)
    write_json(root / 'FINAL_TRANSFER_REPORT_COMPLETED.json', dict(status='completed', at=timestamp(),
        artifact_hashes={str(p): digest(p) for p in [path, *artifacts]}))
    print(f'Final cohort statistics written: {path}', flush=True)


if __name__ == '__main__':
    main()
