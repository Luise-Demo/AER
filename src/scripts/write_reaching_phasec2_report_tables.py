"""Render final report tables from independently audited session summaries."""
from pathlib import Path
import pandas as pd
from src.body.data.reaching_phasec import read_json


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    labels = {'m3_AER6_r8_d12_o1_shared_mixing': 'M3+AER',
        'm6_AER6_r8_d12_o1_shared_mixing': 'M6+AER',
        'm3_E1_r8_d6_o1': 'M3+E1', 'm6_E1_r8_d6_o1': 'M6+E1',
        'm6_aer_F0': 'F0', 'm6_aer_identity': 'identity',
        'm6_aer_sharedF': 'Shared-F', 'm6_aer_contextF': 'Context-F',
        'ldf_aer_contextHead': 'LDF ContextHead', 'ldf_aer_fixed': 'LDF fixed heads',
        'ldf_aer_sharedHead': 'LDF SharedHead', 'm6_aer_gatedF': 'gated F',
        'm3_AER6_r8_d24_o1_shared_mixing': 'M3+AER24',
        'm6_AER6_r8_d24_o1_shared_mixing': 'M6+AER24'}
    lines = ['## Development primary配对统计（60s first）', '',
        '|比较|h ms|均值差|中位差|95% CI|Wilcoxon p|BH q|正向sessions|',
        '|---|---:|---:|---:|---|---:|---:|---:|']
    current = read_json(root/'AER_CURRENT_STATISTICS.json')['families']
    future = read_json(root/'FUTURE_STATISTICS.json')
    for family in [current['representation'], current['AER'], future['F'], future['future_structure']]:
        for row in family:
            if row['context_seconds'] != 60:
                continue
            label = labels.get(row['method_a'], row['method_a']) + ' − ' + labels.get(row['method_b'], row['method_b'])
            lines.append(f"|{label}|{row['horizon_ms']}|{row['mean_delta']:+.5f}|{row['median_delta']:+.5f}|"
                f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]|{row['wilcoxon_p']:.6f}|"
                f"{row['bh_q']:.6f}|{round(row['fraction_improved']*row['n_sessions'])}/{row['n_sessions']}|")
    lines += ['', 'BH保留原登记族全部30/60s比较，未对该60s展示子表重新校正。', '',
        '## 时长敏感性（first context，描述性）', '',
        '|Context s|M3 AER current|M6 AER current|F 128|LDF 128|F 256|LDF 256|',
        '|---|---:|---:|---:|---:|---:|---:|']
    sensitivity = pd.DataFrame(read_json(root/'CONTEXT_DURATION_REPORT_EVIDENCE.json')['summaries'])
    development = pd.read_csv(root/'phaseC2_future_session_summary.csv')

    def mean(table: pd.DataFrame, method: str, seconds: int, horizon: int) -> float:
        rows = table[table.method.eq(method) & table.context_seconds.eq(seconds) &
                     table.horizon_ms.eq(horizon) & table.context_style.eq('first') & table.track.eq('main')]
        assert len(rows) > 0
        return float(rows.mean_r2.mean())

    for seconds in (5, 15, 30, 60, 120):
        table = development if seconds in (30, 60) else sensitivity
        # Identity h0 equals the selected current state and is present in both tables.
        values = [mean(table, method, seconds, horizon) for method, horizon in
            [('m3_aer_identity', 0), ('m6_aer_identity', 0), ('m6_aer_contextF', 128),
             ('ldf_aer_contextHead', 128), ('m6_aer_contextF', 256), ('ldf_aer_contextHead', 256)]]
        lines.append(f'|{seconds}|' + '|'.join(f'{value:.4f}' for value in values) + '|')
    late = pd.DataFrame(read_json(root/'RETROSPECTIVE_REPORT_EVIDENCE.json')['summaries'])
    lines += ['', '## Previously exposed / non-confirmatory旧12会话', '',
              '|方法|30s current|60s current|60s 128ms|60s 256ms|', '|---|---:|---:|---:|---:|']
    methods = ['m3_E1_r8_d6_o1', 'm6_E1_r8_d6_o1', 'm3_AER6_r8_d12_o1_shared_mixing',
        'm6_AER6_r8_d12_o1_shared_mixing', 'm3_AER6_r8_d24_o1_shared_mixing',
        'm6_AER6_r8_d24_o1_shared_mixing', 'm6_aer_identity', 'm6_aer_F0',
        'm6_aer_sharedF', 'm6_aer_contextF', 'ldf_aer_fixed', 'ldf_aer_sharedHead', 'ldf_aer_contextHead']
    for method in methods:
        horizons = set(late[late.method.eq(method)].horizon_ms)
        values = [mean(late, method, seconds, horizon) if horizon in horizons else None
                  for seconds, horizon in [(30, 0), (60, 0), (60, 128), (60, 256)]]
        lines.append('|' + labels.get(method, method) + '|' +
                     '|'.join('—' if value is None else f'{value:.4f}' for value in values) + '|')
    lines += ['', '## 旧12会话已登记current配对统计（60s first）', '',
        '|比较|h ms|均值差|中位差|95% CI|Wilcoxon p|BH q|正向sessions|',
        '|---|---:|---:|---:|---|---:|---:|---:|']
    for family in read_json(root/'RETROSPECTIVE_CURRENT_STATISTICS.json')['families'].values():
        for row in family:
            if row['context_seconds'] != 60:
                continue
            label = labels[row['method_a']] + ' − ' + labels[row['method_b']]
            lines.append(f"|{label}|{row['horizon_ms']}|{row['mean_delta']:+.5f}|{row['median_delta']:+.5f}|"
                f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]|{row['wilcoxon_p']:.6f}|"
                f"{row['bh_q']:.6f}|{round(row['fraction_improved']*row['n_sessions'])}/{row['n_sessions']}|")
    lines += ['', '## 旧12会话已登记future配对统计（60s first）', '',
        '|比较|h ms|均值差|中位差|95% CI|Wilcoxon p|BH q|正向sessions|',
        '|---|---:|---:|---:|---|---:|---:|---:|']
    for family in read_json(root/'RETROSPECTIVE_FUTURE_STATISTICS.json').values():
        for row in family:
            if row['context_seconds'] != 60:
                continue
            label = (labels.get(row.get('method_a'), row.get('method_a', '')) + ' − ' +
                     labels.get(row.get('method_b'), row.get('method_b', ''))) if 'method_a' in row else row['contrast']
            lines.append(f"|{label}|{row['horizon_ms']}|{row['mean_delta']:+.5f}|{row['median_delta']:+.5f}|"
                f"[{row['ci_low']:+.5f}, {row['ci_high']:+.5f}]|{row['wilcoxon_p']:.6f}|"
                f"{row['bh_q']:.6f}|{round(row['fraction_improved']*row['n_sessions'])}/{row['n_sessions']}|")
    (root/'FINAL_REPORT_TABLES.md').write_text('\n'.join(lines)+'\n')
    print('Final tables generated from audited summaries; no model changes.', flush=True)


if __name__ == '__main__':
    main()
