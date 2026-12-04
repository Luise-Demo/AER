"""Review E evidence and lock one current-selected architecture before new F fitting."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.evaluation.report_reaching_phasec1_part_a import markdown_table, endpoint
from src.body.evaluation.run_reaching_phasec1_encoder_diagnostics import require_B_training
from src.body.evaluation.reaching_phasec1_encoder_costs import encoder_accounting
from src.body.trainers.reaching_phasec1 import timestamp


def choose_final_E(raw: pd.DataFrame, shortlist: dict, expected_sessions: set[str], tolerance: float) -> tuple[dict, list[dict]]:
    if set(raw.horizon_ms) != {0}:
        raise ValueError('Future scores cannot enter E architecture selection')
    primary = raw[(raw.context_seconds == 60) & (raw.context_style == 'first')]
    costs = {r['arm']['id']: r['shared_adapter_parameters'] for r in shortlist['scores']}
    scores = []
    for arm in shortlist['arms']:
        data = primary[primary.method == arm['id']]
        if data.duplicated(['session_id', 'seed']).any() or set(data.session_id) != expected_sessions:
            raise RuntimeError('Final E evidence has duplicated or missing sessions')
        if not data.groupby('session_id').seed.apply(lambda x: set(x) == {0, 1, 2}).all():
            raise RuntimeError('All shortlisted sessions require three seeds before final E lock')
        if not np.isfinite(data.mean_r2).all():
            raise ValueError('Nonfinite current evidence cannot select E')
        scores.append(dict(arm=arm, current_r2=float(data.groupby('session_id').mean_r2.mean().mean()),
                           shared_adapter_parameters=costs[arm['id']]))
    best = max(r['current_r2'] for r in scores)
    eligible = [r for r in scores if best - r['current_r2'] <= tolerance + 1e-12]
    eligible.sort(key=lambda r: (r['arm']['dof'], r['shared_adapter_parameters'], r['arm']['rank'], r['arm']['id']))
    return eligible[0]['arm'], scores


def gap_closure(main: pd.DataFrame, method: str, *, samples: int, seed: int) -> dict:
    names = ['old_oe', method, 'gru_current_full_11']
    data = pd.concat([endpoint(main, name, 0) for name in names])
    table = data.pivot(index=['fold_id', 'session_id'], columns='method', values='mean_r2')[names]
    if table.isna().any().any():
        raise ValueError('Gap closure requires identical session sets')
    values = table.to_numpy()
    denominator = float((values[:, 2] - values[:, 0]).mean())
    if denominator <= .01:
        return dict(fraction=None, reason='GRU-minus-OE denominator <= 0.01', denominator=denominator)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(len(values), size=(samples, len(values)))].mean(1)
    den = draws[:, 2] - draws[:, 0]
    valid = den > .01
    fraction = (draws[valid, 1] - draws[valid, 0]) / den[valid]
    return dict(fraction=float((values[:, 1] - values[:, 0]).mean() / denominator), denominator=denominator,
        ci_low=float(np.quantile(fraction, .025)), ci_high=float(np.quantile(fraction, .975)),
        valid_bootstrap_fraction=float(valid.mean()), descriptive_development_target=.5)


def diagnostic_pairs(raw: pd.DataFrame, methods: list[str], value: str, *, samples: int, seed: int) -> list[dict]:
    reduced = session_means(raw, value=value)
    records = []
    for method in methods:
        for reference in ('old_oe', 'gru_current_full_11'):
            a, b = endpoint(reduced, method, 0), endpoint(reduced, reference, 0)
            records.append(dict(method_a=method, method_b=reference, value=value,
                **paired_stats(a, b, value=value, samples=samples, seed=seed)))
    add_bh(records)
    return records


def figures(root: Path, shortlist: dict, main: pd.DataFrame, primary_stats: list[dict],
            geometry: pd.DataFrame) -> list[Path]:
    paths = []
    def save(fig, name):
        path = root / name
        fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches='tight'); plt.close(fig)
        paths.append(path)
    fig, ax = plt.subplots(figsize=(11, 5))
    for record in shortlist['scores']:
        if not record['eligible']:
            continue
        arm = record['arm']; x = int(arm['location'][1:]) - 1
        x += {2: -.2, 4: 0., 8: .2}[arm['rank']] + (-.035 if arm['use_o'] else .035)
        color = '#1565a0' if arm['dof'] == 6 else '#d78129'
        ax.scatter(x, record['mean_current_r2'], edgecolors=color, facecolors=color if arm['use_o'] else 'none',
                   marker='o' if arm['dof'] == 6 else 's', s=40, alpha=.85)
    ax.set_xticks(range(6), [f'E{i}' for i in range(1, 7)])
    ax.set(ylabel='Current R²', title='All seed-0 settings: rank offsets 2 / 4 / 8; filled = O on')
    for dof, color, marker in [(6, '#1565a0', 'o'), (11, '#d78129', 's')]:
        ax.scatter([], [], color=color, marker=marker, label=f'{dof} outputs')
    ax.legend(); ax.grid(axis='y', alpha=.2)
    save(fig, 'E1_current_R2_by_adapter_location.png')
    fig, ax = plt.subplots(figsize=(10, 4.8))
    comparisons = [r for r in primary_stats if r['method_b'] == 'gru_current_full_11']
    for i, r in enumerate(comparisons):
        ax.errorbar(i, r['mean_delta'], yerr=[[r['mean_delta'] - r['ci_low']], [r['ci_high'] - r['mean_delta']]],
                    fmt='o', capsize=5, color='#1565a0')
    ax.axhline(0, color='black', lw=.8)
    ax.set_xticks(range(len(comparisons)), [r['method_a'] for r in comparisons], rotation=20, ha='right')
    ax.set(ylabel='E − GRU-current ΔR²', title='Three-seed session means; paired session bootstrap 95% CI')
    ax.grid(axis='y', alpha=.2)
    save(fig, 'E2_current_gap_to_context_gru.png')
    fig, ax = plt.subplots(figsize=(13, 5.4))
    data = geometry[(geometry.seed == 0) & (geometry.context_seconds == 60) & (geometry.horizon_ms == 0)]
    data = data[data.behavior_conditioned_reliable]
    methods = list(dict.fromkeys(['old_oe', 'gru_current_full_11'] + [a['id'] for a in shortlist['arms']] + sorted(
        m for m in data.method.unique() if m.startswith('e_v2_'))))
    means = data.groupby('method').covariance_mismatch.mean().reindex(methods)
    ax.bar(range(len(methods)), means.to_numpy(), color='#5b8298')
    ax.set_xticks(range(len(methods)), methods, rotation=35, ha='right', fontsize=8)
    ax.set(ylabel='Source-relative covariance mismatch', title='Seed 0 only; reliably covered sessions; lower is better')
    ax.grid(axis='y', alpha=.2)
    save(fig, 'E3_covariance_mismatch_by_adapter.png')
    fig, ax = plt.subplots(figsize=(9, 5))
    for record in shortlist['scores']:
        if record['eligible']:
            arm = record['arm']
            ax.scatter(record['shared_adapter_parameters'], record['mean_current_r2'],
                color=plt.cm.tab10(int(arm['location'][1:]) - 1), marker='o' if arm['use_o'] else 'x', alpha=.65)
    for i in range(1, 7):
        ax.scatter([], [], color=plt.cm.tab10(i - 1), label=f'E{i}')
    ax.set(xlabel='Shared learned adapter parameters', ylabel='Current R²', title='Full seed-0 grid; O on = circle, O off = cross')
    ax.legend(ncol=3); ax.grid(alpha=.2)
    save(fig, 'E4_parameter_efficiency.png')
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_part_b.yaml')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    lock_path = root / 'E_ADAPTER_V2_SELECTION.json'
    if lock_path.exists():
        raise FileExistsError('Final E lock is immutable; do not overwrite or reselect it')
    completed = require_B_training(root)
    dependencies = dict(read_json(root / 'queues/partB_training_v1/FORMAL_RUN_READY.json')['artifact_hashes'])
    dependencies.update(completed['checkpoint_hashes'])
    for path, expected in dependencies.items():
        if digest(Path(path)) != expected:
            raise RuntimeError(f'Executed E dependency changed: {path}')
    for name in ('PART_B_REPRESENTATION_DIAGNOSTICS_COMPLETED.json', 'PART_B_DECODER_DIAGNOSTICS_COMPLETED.json'):
        marker = read_json(root / name)
        if marker['status'] != 'completed':
            raise RuntimeError('All E diagnostics must complete before final E lock')
        for path, expected in marker['artifact_hashes'].items():
            if digest(Path(path)) != expected:
                raise RuntimeError(f'E diagnostic evidence changed: {path}')
        dependencies[str(root / name)] = digest(root / name)
    d_marker = read_json(root / 'PART_B_DECODER_DIAGNOSTICS_COMPLETED.json')
    if digest(root / 'e_v2_decoder_diagnostic.csv') != d_marker['table_sha256']:
        raise RuntimeError('Decoder diagnostic table changed')
    shortlist = read_json(root / 'PART_B_SHORTLIST.json')
    folds = pd.read_csv(root / 'phaseC1_development_folds.csv')
    sessions = set(folds[folds.role == 'fold_test'].session_id)
    raw = pd.read_csv(root / 'e_adapter_v2_runs.csv')
    chosen, scores = choose_final_E(raw, shortlist, sessions, config['phaseC1_partB']['final_tolerance_r2'])
    methods = [a['id'] for a in shortlist['arms']]
    summaries = session_means(raw)
    old = pd.read_csv(root / 'part_a_session_summary.csv')
    main_table = pd.concat([summaries[summaries.method.isin(methods)],
        old[old.method.isin(['old_oe', 'gru_current_full_11']) & (old.horizon_ms == 0)]], ignore_index=True)
    options = dict(samples=config['phaseC1']['bootstrap_samples'], seed=config['phaseC1']['bootstrap_seed'])
    stats = [dict(method_a=method, method_b=reference, horizon_ms=0,
        **paired_stats(endpoint(main_table, method, 0), endpoint(main_table, reference, 0), **options))
        for method in methods for reference in ('old_oe', 'gru_current_full_11')]
    add_bh(stats)
    for record in stats:
        if record['method_b'] == 'old_oe':
            record['gain_evidence'] = 'supported' if record['ci_low'] > 0 and record['bh_q'] < .05 else \
                'not_supported' if record['ci_high'] < 0 else 'insufficient_evidence'
        else:
            record['remaining_gap_evidence'] = 'supported' if record['ci_high'] < 0 and record['bh_q'] < .05 else 'insufficient_evidence'
    decoder = pd.read_csv(root / 'e_v2_decoder_diagnostic.csv')
    if decoder.duplicated(['method', 'decoder', 'session_id', 'seed', 'context_seconds']).any():
        raise RuntimeError('Duplicate decoder diagnostic cells')
    decoder_stats = []
    for method in methods:
        local = decoder[decoder.method == method].rename(columns={'method': 'E_method', 'decoder': 'method'})
        reduced = session_means(local)
        for seconds in (60, 30):
            for name in ('context_D_rank1_four_coefficients', 'supervised_target_linear_D_oracle'):
                a, b = endpoint(reduced, name, 0, seconds), endpoint(reduced, 'frozen_D0', 0, seconds)
                if len(a) != len(sessions) or len(b) != len(sessions) or not (a.seed_count == 3).all() or not (b.seed_count == 3).all():
                    raise RuntimeError('Complete three-seed decoder evidence required')
                decoder_stats.append(dict(E_method=method, method_a=name, method_b='frozen_D0', context_seconds=seconds,
                                           **paired_stats(a, b, **options)))
    add_bh(decoder_stats)
    geometry = pd.concat([pd.read_csv(root / 'e_adapter_v2_representation_diagnostics.csv'),
                          pd.read_csv(root / 'gru_representation_diagnostics.csv')], ignore_index=True)
    for method in methods:
        data = geometry[(geometry.method == method) & (geometry.horizon_ms == 0) & (geometry.context_seconds == 60)]
        if set(data.session_id) != sessions or not data.groupby('session_id').seed.apply(lambda x: set(x) == {0, 1, 2}).all():
            raise RuntimeError('Complete three-seed representation evidence required')
    probe_stats = diagnostic_pairs(geometry, methods, 'source_linear_probe_r2', **options)
    covariance_stats = []
    for method in methods:
        local = geometry[(geometry.method.isin([method, 'old_oe'])) & (geometry.horizon_ms == 0) & (geometry.context_seconds == 60)]
        reliability = local.groupby(['method', 'fold_id', 'session_id']).behavior_conditioned_reliable.agg(['all', 'count'])
        eligible = reliability[reliability['all'] & (reliability['count'] == 3)]
        sets = [set(eligible.loc[m].index) if m in eligible.index.get_level_values(0) else set() for m in (method, 'old_oe')]
        shared = sets[0] & sets[1]
        if len(shared) < 3:
            covariance_stats.append(dict(method_a=method, method_b='old_oe', n_sessions=len(shared), evidence='insufficient_evidence'))
            continue
        local = local[[tuple(v) in shared for v in local[['fold_id', 'session_id']].to_numpy()]]
        reduced = session_means(local, value='covariance_mismatch')
        covariance_stats.append(dict(method_a=method, method_b='old_oe', favorable_direction='negative',
            **paired_stats(endpoint(reduced, method, 0), endpoint(reduced, 'old_oe', 0), value='covariance_mismatch', **options)))
    add_bh(covariance_stats)
    covariance_frame = pd.DataFrame(covariance_stats).reindex(columns=
        ['method_a', 'method_b', 'n_sessions', 'mean_delta', 'ci_low', 'ci_high', 'bh_q'])
    closure = {method: gap_closure(main_table, method, **options) for method in methods}
    write_json(root / 'PART_B_STATISTICS.json', json_finite(dict(primary_current=stats, decoder_analysis=decoder_stats,
        source_probe=probe_stats, covariance=covariance_stats, gap_closure=closure,
        multiplicity_families='primary current; decoder; source probe; covariance', inference_unit='session',
        seed_aggregation='within session first', scope='development_selected_exploratory', old_meta_test_used=False)))
    write_csv(root / 'part_b_session_summary.csv', summaries.to_dict('records'))
    accounting = encoder_accounting(config)
    images = figures(root, shortlist, main_table, stats, geometry)
    score_table = pd.DataFrame([dict(method=r['arm']['id'], location=r['arm']['location'], dof=r['arm']['dof'],
        rank=r['arm']['rank'], O=r['arm']['use_o'], current_r2=r['current_r2'],
        shared_adapter_parameters=r['shared_adapter_parameters']) for r in scores])
    report = root / 'ENCODER_ADAPTER_V2_REPORT.md'
    if report.exists():
        raise FileExistsError('Preserve the completed Part B report')
    body = f'''# Structured encoder adaptation — Part B

本阶段仅使用按日期冻结的三个 development folds。Seed-0 grid 覆盖 E1–E6、rank 2/4/8、6/11 outputs 和 O on/off。先选各预算最佳及另一位置最佳，随后补齐三个 seeds。源 E0/F0/D0 冻结，选择只使用 current，identity loss=0.0001，moment/smooth losses 未启用。所有未入围设置及数值失败保留在完整 screen 表与 shortlist JSON 中。

## Three-seed finalists and current-only lock

{markdown_table(score_table, list(score_table.columns))}

按预先固定的 0.005 R² 容差及较小预算/共享参数/rank 顺序，最终 E=`{chosen['id']}`。只采用 E；context D 与 supervised D oracle 均未加入主模型。结构化修正使用共享右因子的低秩矩阵族；这明确推广了原 diagonal-factor 参数化。保留原 alpha_E，因此 6/11 个 nominal current-active outputs 的有效调制维度上界为 5/10；实际 Jacobian 与方向秩另存于诊断目录。共享 basis 参数与 neural empirical moments 单独计数。

{markdown_table(pd.DataFrame(stats), ['method_a','method_b','mean_delta','ci_low','ci_high','median_delta','wilcoxon_p','bh_q','fraction_improved'])}

{markdown_table(pd.DataFrame([dict(method=m, **v) for m,v in closure.items()]), ['method','fraction','ci_low','ci_high'])}

Gap closure 的 50% 是描述性目标。区间是对 development-selected 模型条件化的 session bootstrap，不能视为独立确认或性能等价证明。完整 date-cluster 敏感性与 session deltas 见统计 JSON。最终模型是否达到目标必须根据实际区间与剩余差距判断。

## State and readout evidence

{markdown_table(pd.DataFrame(probe_stats), ['method_a','method_b','mean_delta','ci_low','ci_high','bh_q'])}

{markdown_table(covariance_frame, ['method_a','method_b','n_sessions','mean_delta','ci_low','ci_high','bh_q'])}

Source-linear probes 使用 source-train-only 的固定 16D 输入。Covariance 使用三个 seeds 均可靠的共同 sessions，负 delta 有利；这只是 source-relative 几何描述，不是内在流形恢复或真实 drift 因果分离。所有位置的 seed-0 图和最终入围的三-seed 统计分开解释。

{markdown_table(pd.DataFrame(decoder_stats), ['E_method','method_a','context_seconds','mean_delta','ci_low','ci_high','bh_q','fraction_improved'])}

Context D 仅增加四个 learned outputs（rank-1 矩阵两系数、偏置两系数），共享 head/bases 在 development train 拟合。Supervised target D oracle 使用目标 train 的标签与状态、固定 ridge 0.01；validation 仅报告，test 与训练严格分开。Oracle gains 代表带目标监督的线性可读出性，不是可部署的无监督收益；oracle 未改善也不是信息上限的证明。以上诊断发生于最终 E lock 之前，且不改变 current-only E 排序。

## Figures and costs

{chr(10).join(f'![{p.stem}]({p.name})' for p in images)}

`E_ADAPTER_PARAMETER_ACCOUNTING.csv` 保存 frozen/shared 参数、学习输出与有效维度、经验统计、实测 context latency、解析 multiply-add FLOPs、离线成本。E4/E5 在 query batch 构造动态权重，E6 另有 O-calibrated context 编码成本，均明确计入；解析 FLOPs 的省略项已列出。

本报告结束 E 搜索与诊断。新 F oracle/basis 尚须在锁定的 E 下重建；旧 Phase C K4 不得复用。旧 meta-test 与 Loco 均未进入 E 选择。
'''
    report.write_text(body)
    selected_checkpoints = {path: expected for path, expected in completed['checkpoint_hashes'].items()
                            if f'/models/{chosen["id"]}/' in path}
    if len(selected_checkpoints) != 9:
        raise RuntimeError('Final E requires all three folds × three seeds')
    for name in ('PART_B_SHORTLIST.json', 'e_adapter_v2_runs.csv', 'e_v2_decoder_diagnostic.csv',
                 'e_adapter_v2_representation_diagnostics.csv', 'PART_B_STATISTICS.json', 'PART_B_DIAGNOSTIC_PROTOCOL.md'):
        dependencies[str(root / name)] = digest(root / name)
    for path in (report, accounting, *images, Path(args.config).resolve()):
        dependencies[str(path)] = digest(path)
    for path in (Path(__file__), Path('src/body/evaluation/run_reaching_phasec1_encoder_diagnostics.py'),
                 Path('src/body/evaluation/run_reaching_phasec1_decoder_diagnostics.py'),
                 Path('src/body/models/reaching_phasec1_readout.py')):
        dependencies[str(path.resolve())] = digest(path)
    write_json(lock_path, dict(status='locked', at=timestamp(), selected_arm=chosen, candidate_scores=scores,
        checkpoint_hashes=selected_checkpoints, artifact_hashes=dependencies, selection_horizon_ms=0,
        tolerance_r2=config['phaseC1_partB']['final_tolerance_r2'], objective='current_MSE',
        source_identity_weight=config['phaseC1_partB']['source_identity_weight'], moment_weight=0., temporal_weight=0.,
        F_adaptation_used_for_selection=False, decoder_diagnostics_completed_before_lock=True,
        D_adapter_in_primary=False, old_meta_test_used=False, Loco_used=False))
    print(f'Final E locked after decoder diagnostics: {chosen["id"]}', flush=True)


if __name__ == '__main__':
    main()
