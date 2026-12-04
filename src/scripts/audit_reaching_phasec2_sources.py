"""Read formal source checkpoints and freeze the independent C.2 provenance."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import argparse
import csv
from pathlib import Path
import shutil
import numpy as np
import torch

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.data.reaching_phasec1 import prepare_folds
from src.body.trainers.reaching_phasec import load_base
from src.body.trainers.reaching_phasec1 import timestamp


REPORTS = ['outputs/reaching/phaseC1_encoder_adapter/PHASEC1_CONTEXT_GRU_AND_ENCODER_ADAPTER_REPORT.md',
    'INDY_PHASEC_CONTEXT_ADAPTATION_REPORT.md',
    'outputs/reaching/f_structural/REACHING_F_STRUCTURAL_STOCHASTIC_CHARACTERIZATION_REPORT.md',
    'INDY_PHASEB_CROSS_SESSION_DRIFT_REPORT.md', 'REACHING_GRU_CONSISTENCY_AND_F_ATTRIBUTION_REPORT.md']


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/reaching/phaseC2_aer.yaml')
    args = parser.parse_args()
    config, _ = load_config(args.config)
    root = Path(config['outputs']['phaseC2_root']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / 'PHASEC2_PROVENANCE_AUDIT.json'
    if destination.exists():
        saved = read_json(destination)
        for filename, expected in saved['artifact_hashes'].items():
            if digest(Path(filename)) != expected:
                raise RuntimeError(f'Provenance dependency changed: {filename}')
        print('Reusing verified immutable Phase C.2 provenance', flush=True)
        return
    audit_path = Path(config['phaseC1']['old_phaseC_root']) / 'provenance_audit.json'
    audit = read_json(audit_path)
    assert audit['source_session'] == 'indy_20160411_02'
    assert audit['channel_registry'] == [f'M1 {i:03d}' for i in range(1, 97)]
    rows = prepare_folds(audit_path.parent, root, config['phaseC1'])
    alias = root / 'phaseC1_development_folds.csv'
    old_folds = Path(config['phaseC2']['previous_root']) / alias.name
    assert digest(alias) == digest(old_folds), 'Original rolling chronology must be preserved'
    shutil.copyfile(alias, root / 'phaseC2_development_folds.csv')
    models = []
    paths = [Path(p).resolve() for p in REPORTS]
    paths += [Path(args.config).resolve(), audit_path.resolve(), old_folds.resolve(),
        (root / 'phaseC2_development_folds.csv'), alias,
        root / 'REQUEST.md', root / 'PHASEC2_DESIGN_REVIEW.md',
        Path('src/body/trainers/reaching_dynamics.py').resolve(),
        Path('src/body/models/reaching_decoders.py').resolve(),
        Path('src/body/data/odoherty_reaching.py').resolve(),
        Path('src/body/data/reaching_phasec.py').resolve(),
        Path('src/body/data/reaching_phasec1.py').resolve()]
    for record in audit['models']:
        path = Path(record['checkpoint']).resolve()
        if digest(path) != record['checkpoint_sha256']:
            raise RuntimeError(f'Formal checkpoint hash changed: {path}')
        cp = load_checkpoint(path, map_location='cpu', weights_only=False)
        entry = {k: record[k] for k in ('model', 'seed', 'checkpoint', 'checkpoint_sha256')}
        entry.update(tensors={k: list(v.shape) for k, v in cp['model_state'].items()},
            frozen_parameters=sum(v.numel() for v in cp['model_state'].values()),
            arm=cp.get('arm'), arm_config=cp.get('arm_config'),
            behavior_lag_ms=cp.get('behavior_lag_ms'), epoch=cp.get('epoch'))
        if record['model'] in ('M3', 'M6'):
            assert cp['behavior_lag_ms'] == 50
            for key in ('neural_mean', 'neural_std', 'velocity_mean', 'velocity_std'):
                np.testing.assert_allclose(cp['normalization'][key], audit['normalization'][key], rtol=0, atol=0)
            kind = record['model'].lower()
            base = load_base(audit, config, record['seed'], kind, torch.device('cpu'))
            assert base.encoder.input_dim == 96 and base.encoder.output_dim == 16
            assert base.encoder.gru.input_size == 64 and base.encoder.gru.hidden_size == 64
            assert (base.dynamics is None) == (kind == 'm3')
            expected_rollout = 96 if kind == 'm6' else 0
            assert cp['arm_config']['train_rollout_steps'] == expected_rollout
            entry['source_future_behavior_horizons_ms'] = list(range(4, 385, 4)) if kind == 'm6' else []
            entry['source_checkpoint_selection'] = 'validation_current'
        paths.append(path)
        models.append(entry)
    write_json(root / 'resolved_config.json', config)
    paths.append(root / 'resolved_config.json')
    overlap = sorted({r['session_id'] for r in rows if r['role'] == 'validation'} &
                     {r['session_id'] for r in rows if r['role'] == 'fold_test'})
    result = dict(status='passed', at=timestamp(), models=models,
        source_session=audit['source_session'], channel_registry=audit['channel_registry'],
        normalization=audit['normalization'], rolling_role_overlap=overlap,
        prerequisite_reports_read=REPORTS, old_metatest_read_for_C2=False, Loco_read_for_C2=False,
        Loco_previously_exposed_in_C1=True, current_only_E1_rank=8, current_only_E1_outputs=6,
        LDF_source_future_steps=96, LDF_source_selection='validation_current',
        LDF_current_future_weights=[1., 1.],
        artifact_hashes={str(p): digest(p) for p in paths})
    write_json(destination, result)
    table = '\n'.join(f'| {r["model"]} | {r["seed"]} | {r["frozen_parameters"]} | {r["checkpoint_sha256"]} |' for r in models)
    text = f'''# Phase C.2 来源与模型审计

实际检查 {len(models)} 个正式 source checkpoints 的哈希、张量形状与配置；M3/M6 的 96 通道、64D projection/GRU、16D state、50-ms lag 和四组 normalization 数值均核对通过。

| Source model | seed | state-dict entries 参数总数 | SHA256 |
| --- | ---: | ---: | --- |
{table}

M3 无 dynamics，M6 以 4–384 ms 的密集未来目标联合训练。源 checkpoint 都按 validation current 选择；LDF 将匹配该源监督/选择协议，去掉 F 与 latent loss。

复用 C.1 的三个 rolling folds，文件哈希一致。跨 fold validation/test 角色重叠 sessions：{', '.join(overlap)}。这些是开发与机制证据，不是新独立确认。

五份要求报告均已读取；原 checkpoint/config、数据加载与报告的实际哈希见同目录 JSON。本阶段尚未读取 late Indy 或 Loco 用于新的训练/选择。C.1 已暴露 Loco，不能再称其为新保留确认集。

Phase C.2 独立输出目录：`{root}`。原结果保持不变。
'''
    (root / 'PHASEC2_PROVENANCE_AUDIT.md').write_text(text)
    print(f'Provenance passed: {len(models)} source checkpoints; dense M6 supervision verified', flush=True)


if __name__ == '__main__':
    main()
