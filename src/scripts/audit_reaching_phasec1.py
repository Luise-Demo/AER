"""Inspect actual Phase C tensors and prepare a separate development study."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint

import argparse
import csv
import datetime as dt
from src.body.utils import artifact_json as json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_csv, write_json
from src.body.data.reaching_phasec1 import prepare_folds


def inspect_checkpoints(old: Path, audit: dict) -> dict:
    choice = read_json(old / 'chronological/C3_selection.json')
    records, hashes = [], {}
    for seed in (0, 1, 2):
        for model, label in (('GRU-current', 'Context_GRU_current'),
                             ('GRU-future-MH-dense-[0:4:384ms]', 'Context_GRU_future_MH_dense')):
            directory = old / 'chronological' / label / f'seed{seed}'
            path = directory / 'best_checkpoint.pt'
            expected = read_json(directory / 'completed.json')['checkpoint_sha256']
            if digest(path) != expected:
                raise ValueError(f'Historical context checkpoint changed: {path}')
            saved = load_checkpoint(path, map_location='cpu', weights_only=False)
            state = saved['model_state']
            source = next(r for r in audit['models'] if r['model'] == model and r['seed'] == seed)
            source_path = Path(source['checkpoint'])
            if digest(source_path) != source['checkpoint_sha256']:
                raise ValueError(f'Historical source checkpoint changed: {source_path}')
            base = load_checkpoint(source_path, map_location='cpu', weights_only=False)['model_state']
            if not all(torch.equal(value, state['base.' + key]) for key, value in base.items()):
                raise ValueError('Frozen source tensors differ from the original checkpoint')
            dof = state['head.2.bias'].numel()
            rank = state['u'].shape[1]
            assert dof == 11 and rank == 9 and state['u'].shape == state['v'].shape == (64, 9)
            assert state['head.0.weight'].shape == (38, 322)
            matrices = torch.einsum('ik,jk->kij', state['u'].double(), state['v'].double())
            basis_rank = int(torch.linalg.matrix_rank(matrices.flatten(1)))
            tensors = []
            for key, value in state.items():
                location = ('frozen_source' if key.startswith('base.') else
                            'fixed_normalization' if key.startswith('calibration.') else
                            'pre_activation_projection_residual' if key in ('u', 'v') else
                            'context_inference')
                tensors.append(dict(name=key, shape=list(value.shape), entries=value.numel(),
                                    dtype=str(value.dtype), role=location))
            rows = state['base.decoder.weight'].shape[0]
            records.append(dict(seed=seed, model=model, context_checkpoint=str(path),
                source_checkpoint=str(source_path), checkpoint_sha256=expected,
                source_checkpoint_sha256=source['checkpoint_sha256'], source_tensors_unchanged=True,
                context_head_input=322, context_head_hidden=38, target_nominal_outputs=dof,
                current_active_nominal_outputs=dof, future_active_nominal_outputs=dof if rows > 2 else 0,
                projection_modulation_basis_rank=basis_rank,
                effective_modulation_dimension_upper_bound=basis_rank + 1,
                gate_coefficient_product_nonidentifiable=True, future_heads=rows // 2,
                frozen_backbone_parameters=sum(v.numel() for v in base.values()),
                shared_adapter_parameters=sum(v.numel() for k, v in state.items()
                    if not k.startswith(('base.', 'calibration.'))), tensors=tensors))
            hashes[str(path)] = expected
            hashes[str(source_path)] = source['checkpoint_sha256']
    return dict(status='passed', records=records, checkpoint_hashes=hashes,
        existing_conditioned_paths=['observation_calibration', 'pre_activation_input_projection'],
        absent_conditioned_paths=['W_ih', 'W_hh', 'recurrent_hidden_modulation', 'readout_modulation'],
        output_map=[dict(index=0, transform='sigmoid', meaning='alpha_O',
                        acts_on='input mean and log-std interpolation'),
                    dict(index=1, transform='sigmoid', meaning='alpha_E',
                        acts_on='scalar multiplier of the projection residual')] +
                   [dict(index=i + 2, transform='identity', meaning=f'a[{i}]',
                         acts_on=f'rank-one shared projection basis {i}') for i in range(9)],
        old_selection_sha256=digest(old / 'chronological/C3_selection.json'))


def architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set(xlim=(0, 15), ylim=(0, 8.2)); ax.axis('off')
    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12',
                                   facecolor=color, edgecolor='#334155', linewidth=1.1))
        ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=10)
    def arrow(a, b, color='#334155', style='-'):
        ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='->', color=color,
                    linewidth=1.7, linestyle=style))
    box(.3, 6.0, 3.1, 1.2, 'Fixed source reference\n+ target neural context\nraw counts only', '#e0f2fe')
    box(4.1, 6.0, 4.1, 1.2, 'Two independent neural TCNs (32D)\nrelative delta + |delta|: 128 values\n+ 194 source-relative moment features', '#e0f2fe')
    box(9.0, 6.0, 3.5, 1.2, 'MLP: 322 -> 38 -> 11\nalpha_O, alpha_E, a[0:9]\nNo latent Cz input', '#ffedd5')
    arrow((3.55, 6.6), (3.96, 6.6)); arrow((8.35, 6.6), (8.85, 6.6))
    nodes = [(.3, 2.8, 1.6, 'Query spikes\n[B,100,96]'),
             (2.3, 2.8, 1.9, 'Context-O\nmean/log-std'),
             (4.7, 2.8, 2.0, 'Frozen Linear\n96 -> 64'),
             (7.2, 2.8, 2.4, 'p + alpha_E\n* U diag(a) V^T p'),
             (10.1, 2.8, 1.1, 'SiLU'),
             (11.8, 2.8, 2.5, 'Frozen GRU\nW_ih, W_hh unchanged')]
    for x, y, w, label in nodes:
        box(x, y, w, 1.05, label, '#ffedd5' if x in (2.3, 7.2) else '#f1f5f9')
    for first, second in zip(nodes, nodes[1:]):
        arrow((first[0]+first[2]+.12, 3.32), (second[0]-.13, 3.32))
    arrow((10.0, 5.87), (3.25, 4.0), '#c2410c', '--')
    arrow((11.3, 5.87), (8.4, 4.0), '#c2410c', '--')
    box(8.6, .65, 3.2, 1.0, 'Frozen output projection\nhidden 64 -> state 64', '#f1f5f9')
    box(3.6, .65, 4.1, 1.0, 'Frozen linear readout\ncurrent: 1 head; future: 97 heads\nall receive the same adapted state', '#f1f5f9')
    arrow((13.05, 2.65), (11.0, 1.79)); arrow((8.46, 1.15), (7.86, 1.15))
    ax.text(.3, 7.8, 'Actual Phase C Context-GRU: context-conditioned paths in orange',
            fontsize=16, weight='bold')
    ax.text(.3, .05, '11 nominal outputs; alpha_E * a has a scaling ambiguity. '
            'Recurrent and readout parameters are frozen.', fontsize=11)
    fig.savefig(path, dpi=180, bbox_inches='tight'); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC1_encoder_adapter.yaml')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC1_root']).resolve()
    old = Path(config['phaseC1']['old_phaseC_root']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'context_gru_module_map.json'
    if target.exists():
        raise FileExistsError('Audit exists; inspect it instead of overwriting historical evidence')
    prior = read_json(old / 'FINAL_ARTIFACTS_ACCEPTANCE.json')
    assert prior['status'] == 'passed'
    assert digest(Path('INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md')) == prior['workspace_report_sha256']
    audit = read_json(old / 'provenance_audit.json')
    assert digest(Path('src/body/data/odoherty_reaching.py')) == audit['preprocessing_code_sha256']
    result = inspect_checkpoints(old, audit)
    folds = prepare_folds(old, root, config['phaseC1'])
    reports = [Path('INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md'),
               Path('outputs/reaching/f_structural/REACHING_F_STRUCTURAL_STOCHASTIC_CHARACTERIZATION_REPORT.md'),
               Path('INDY_PHASEB_CROSS_SESSION_DRIFT_REPORT.md'),
               Path('outputs/reaching/f_diagnostics/REACHING_F_TIMESCALE_AND_BEHAVIOR_DIAGNOSTIC_REPORT.md'),
               Path('REACHING_GRU_CONSISTENCY_AND_F_ATTRIBUTION_REPORT.md')]
    result.update(created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                  code_sha256=digest(Path('src/body/models/reaching_context_adaptation.py')),
                  inspected_report_hashes={str(p.resolve()): digest(p) for p in reports},
                  prior_acceptance_sha256=digest(old / 'FINAL_ARTIFACTS_ACCEPTANCE.json'),
                  folds_sha256=digest(root / 'phaseC1_development_folds.csv'))
    write_json(target, result)
    architecture(root / 'CONTEXT_GRU_ACTUAL_ARCHITECTURE.png')
    lines = ['# Context-GRU implementation audit', '',
        '本记录在 Phase C.1 新实验前，从六个正式 Context-GRU checkpoint 和其 source tensor 逐一核对得到。',
        '全部 source tensors 与原 checkpoint 精确相同；不是依据历史性能报告猜测架构。', '',
        '| 问题 | 实际实现 |', '|---|---|',
        '| 1 context 输入 | 96D raw neural chunks；无 behavior label、无 latent Cz |',
        '| 2 reference 如何进入 | 固定 source 8×4s；与 target 使用同两组 TCN，形成差及绝对差 |',
        '| 3 target 如何进入 | source-normalized raw counts；另取短 context mean/std |',
        '| 4 context encoder | 两个独立 TemporalContextEncoder：Linear(96,32)、depthwise Conv1d(k5)、SiLU、pointwise Conv1d、SiLU；按有效样本加权池化。MLP 322→38→11 |',
        '| 5 十一个值 | index0=alpha_O，index1=alpha_E（sigmoid），index2..10=9 个无约束 rank-one 系数 |',
        '| 6 作用位置 | alpha_O 插值 raw input mean/log-std；alpha_E 与 a 只调制 64D input projection 的输出 |',
        '| 7 运算 | p_adapt=p+alpha_E*U diag(a) Vᵀp；U,V 是共享学习的 [64,9] |',
        '| 8 input projection | 直接改变 projection 的激活；Linear weight/bias 保持冻结。等效左乘会同时改变有效 weight 与 bias |',
        '| 9 W_ih | 没有直接调制，冻结 |',
        '| 10 W_hh | 没有直接调制，冻结 |',
        '| 11 hidden state | 因输入改变而间接改变；没有独立 hidden modulation |',
        '| 12 readout | output_projection 与 decoder 权重均冻结 |',
        '| 13 current/future 位置 | 完全相同；source backbone/heads 的训练目标不同 |',
        '| 14 future 97 heads | 全部冻结，覆盖 0:4:384ms |',
        '| 15 是否直接调 heads | 否；所有 heads 共享受到输入调制影响的 recurrent state |',
        '| 16 DOF | 名义 11，current-active 11；9 个 basis 系数与 alpha_E 乘积非唯一，加 alpha_O 后调制族维数上界 10；另有192个经验统计量 |', '',
        '具体 tensor shapes、逐 seed basis rank、checkpoint hashes 见 context_gru_module_map.json。', '',
        '## Part A 变体适用性', '',
        '实际路径是 O calibration 与 pre-activation input-projection residual。执行 Full、minus O / projection-only、minus projection / O-only、both-off。',
        '不存在 recurrent、hidden 或 readout 调制，故其 only/minus 变体不伪造为独立模型；这些机制不能由旧实现证明。',
        'restricted retraining 分别重训 O-only、projection-only、Full；关闭所有适配作为 frozen reference。',
        '历史 checkpoint 的 knockout 只在 DEVELOPMENT POOL 执行；部分 session 曾参与其训练/选择，因此是已训练网络的路径依赖，不是新 held-out 泛化证据。',
        '新 restricted/DOF/objective 模型从正式 source backbone 重训于各 rolling fold；不得复用见过 fold-test 的旧 adapter。', '',
        '## Rolling folds', '', '| fold | train | validation | fold-test |', '|---|---:|---:|---:|']
    for fold in ('fold1', 'fold2', 'fold3'):
        local = [r for r in folds if r['fold_id'] == fold]
        counts = [sum(r['role'] == role for r in local) for role in ('train', 'validation', 'fold_test')]
        lines.append(f'| {fold} | {counts[0]} | {counts[1]} | {counts[2]} |')
    lines += ['', '日期相同的 sessions 保持同组；边界只由日期数量决定。fold-test 被用于开发选择，因此统计属于开发/机制证据。',
        '旧 chronological meta-test 全部标记 retrospective_reserved，锁定全部结构/模型后只做一次 previously exposed / non-confirmatory evaluation。', '',
        '![实际条件化路径](' + str(root / 'CONTEXT_GRU_ACTUAL_ARCHITECTURE.png') + ')', '']
    (root / 'CONTEXT_GRU_IMPLEMENTATION_AUDIT.md').write_text('\n'.join(lines))
    write_json(root / 'initial_design_config.json', dict(config=config,
        config_sha256=digest(Path(args.config)), created_at=result['created_at'],
        stage='Part A preparation; Part B requires the completed advantage report',
        report_scope='development/mechanistic study; no independent Indy confirmatory claim'))
    print(json.dumps(dict(status='passed', checkpoints=len(result['records']),
        tensor_records=sum(len(r['tensors']) for r in result['records']),
        fold_counts={f: {role: sum(r['fold_id'] == f and r['role'] == role for r in folds)
            for role in ('train', 'validation', 'fold_test')} for f in ('fold1', 'fold2', 'fold3')}), indent=2))


if __name__ == '__main__':
    main()
