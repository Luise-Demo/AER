"""Add frozen Part A references to the completed Part C comparison registry."""
from pathlib import Path
import pandas as pd
from src.body.data.reaching_phasec import read_json, digest, write_json
from src.body.trainers.reaching_phasec1_basis import verify_hashes
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    marker = read_json(root / 'PART_C_ADAPTATION_COMPLETED.json')
    if marker['status'] != 'completed' or marker['fitted_models'] != 90:
        raise RuntimeError('Complete the new flow comparisons first')
    verify_hashes(marker['artifact_hashes'])
    old_lock = read_json(root / 'PART_A_DECISIONS.json')
    verify_hashes(old_lock['artifact_hashes'])
    table = root / 'e_v2_context_F_runs.csv'
    raw = pd.read_csv(table)
    chosen = ['frozen_m6', 'target_stat', 'old_oe', 'gru_current_full_11',
              'gru_current_observation_only_1', 'gru_current_projection_only_11',
              'gru_future_full_11', 'gru_future_observation_only_1', 'gru_future_projection_only_11']
    parts = [pd.read_csv(root / name) for name in ('context_gru_restricted_variants.csv',
             'gru_dof_ablation.csv', 'gru_matched_backbone.csv', 'gru_objective_ablation.csv')]
    references = pd.concat(parts, ignore_index=True)
    references = references[references.method.isin(chosen)].copy()
    keys = ['fold_id', 'session_id', 'seed', 'method', 'context_seconds', 'context_style', 'repeat', 'horizon_ms']
    if (references.groupby(keys).mean_r2.nunique()>1).any():
        raise RuntimeError('Archived duplicate references disagree')
    references = references.drop_duplicates(keys)
    if set(references.method) != set(chosen):
        raise RuntimeError('Missing final comparison baselines')
    references['track'] = 'main'
    references['comparison_training_contexts'] = 'Part_A_dynamic_episode_sampling'
    raw = raw[~raw.method.isin(chosen)].copy()
    raw['comparison_training_contexts'] = 'Part_C_fixed_six_contexts_per_training_session'
    joined = pd.concat([raw, references], ignore_index=True)
    if joined.duplicated(['track', *keys]).any():
        raise RuntimeError('Duplicate comparison observations')
    joined.to_csv(table, index=False)
    write_json(root / 'PART_C_BASELINES_INTEGRATED.json', dict(at=timestamp(), status='completed',
        table_sha256=digest(table), added_methods=chosen, added_rows=len(references),
        archived_reference_data_unchanged=True))


if __name__ == '__main__':
    main()
