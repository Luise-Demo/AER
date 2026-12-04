"""Independently audit frozen tensors, budget accounting and paired screen episodes."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from src.body.data.reaching_phasec import digest, read_json, write_json
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    completed = read_json(root / 'AER_BASE_SCREEN_COMPLETED.json')
    assert completed['status'] == 'completed' and completed['fits'] == 78
    selection_path = root / 'AER_BASE_SCREEN_SELECTION.json'
    assert digest(selection_path) == completed['selection_sha256']
    selection = read_json(selection_path)
    verify_hashes(completed['checkpoint_hashes'])
    verify_hashes(selection['artifact_hashes'])
    destination = root / 'AER_BASE_INDEPENDENT_VERIFICATION.json'
    if destination.exists():
        prior = read_json(destination)
        assert prior['status'] == 'passed'
        verify_hashes(prior['artifact_hashes'])
        print('Reusing unchanged, passed AER base independent audit', flush=True)
        return
    assert not selection['fold_test_scores_used'] and selection['selection_horizon_ms'] == 0
    table = pd.read_csv(root / 'aer_screen_runs.csv')
    assert set(table.selection_split) == {'validation'} and set(table.horizon_ms) == {0}
    assert set(table.seed) == {0}
    provenance = read_json(root / 'PHASEC2_PROVENANCE_AUDIT.json')
    sources = {r['model'].lower(): load_checkpoint(r['checkpoint'], map_location='cpu', weights_only=False)['model_state']
        for r in provenance['models'] if r['model'] in ('M3', 'M6') and r['seed'] == 0}
    history_epochs, max_validation_error, artifacts = 0, 0., {}
    for filename, expected in completed['checkpoint_hashes'].items():
        path = Path(filename)
        saved = load_checkpoint(path, map_location='cpu', weights_only=False)
        item = read_json(path.parent / 'completed.json')
        arm = item['arm']
        assert item['contract'] == saved['contract'] and item['checkpoint_sha256'] == expected
        verify_hashes(item['contract']['dependencies'])
        state = saved['model_state']
        actual = {k[5:]: v for k, v in state.items() if k.startswith('base.')}
        original = sources[arm['base']]
        assert actual.keys() == original.keys()
        assert all(torch.equal(v, original[k]) for k, v in actual.items())
        shared_count = sum(v.numel() for k, v in state.items()
                           if not k.startswith(('base.', 'calibration.')))
        audit = item['final_modulation_audit']
        assert shared_count == audit['shared_adapter_parameters']
        assert state['head.2.weight'].shape[0] == arm['dof'] == 6
        assert audit['O_gate_count'] == 1 and audit['E_coefficient_count'] == 5
        assert not audit['alpha_E_scale_redundancy']
        if arm['location'] in ('AER0', 'AER1'):
            assert audit['aggregate_matrix_rank_upper_bound'] == 96
        history = read_json(path.parent / 'history.json')
        for row in history:
            values = [row[k] for k in ('current_loss', 'source_identity_loss', 'target_trust_loss',
                'channel_diagonal_energy', 'channel_mixing_energy', 'last_gradient_norm')]
            assert np.isfinite(values).all() and min(values) >= 0
        assert len(history) == item['epochs']
        history_epochs += len(history)
        validation = pd.read_csv(path.parent / 'best_validation.csv')
        assert set(validation.horizon_ms) == {0} and set(validation.context_seconds) == {30, 60}
        value = float(validation.mean_r2.mean())
        max_validation_error = max(max_validation_error,
            abs(value-item['best_validation_r2']), abs(value-saved['validation_r2']))
        assert max_validation_error < 1e-10
        artifacts[str(path.parent / 'completed.json')] = digest(path.parent / 'completed.json')
    episodes, pairs = 0, 0
    for fold in ('fold1', 'fold2', 'fold3'):
        directories = [Path(name).parent / 'indices' for name in completed['checkpoint_hashes']
            if Path(name).parent.parent.name.startswith('m3_') and f'/{fold}/' in name]
        for m3 in sorted(directories):
            method = m3.parent.parent.name
            m6 = root / fold / 'partB/models' / method.replace('m3_', 'm6_', 1) / 'seed0/indices'
            names = {p.name for p in m3.glob('*.npz')} & {p.name for p in m6.glob('*.npz')}
            assert names
            for name in names:
                with np.load(m3 / name, allow_pickle=False) as a, np.load(m6 / name, allow_pickle=False) as b:
                    assert set(a.files) == set(b.files)
                    for key in a.files:
                        np.testing.assert_array_equal(a[key], b[key])
                episodes += 1
            pairs += 1
    assert pairs == 39
    artifacts[str(selection_path)] = digest(selection_path)
    artifacts[str(Path(__file__).resolve())] = digest(Path(__file__))
    write_json(destination, dict(status='passed', at=timestamp(),
        checkpoints=78, paired_source_configurations=pairs, matched_training_episodes=episodes,
        checked_history_epochs=history_epochs, max_validation_mean_reconciliation_error=max_validation_error,
        source_tensors_bitwise_unchanged=True, budget_and_separate_loss_accounting=True,
        selection_current_validation_only=True, artifact_hashes=artifacts))
    print(f'AER base independent audit passed: 78 checkpoints, {pairs} pairs, {episodes} episodes', flush=True)


if __name__ == '__main__':
    main()
