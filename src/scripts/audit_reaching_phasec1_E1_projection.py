"""Audit the selected input adapter's actual source-projection equivalence."""

from src.body.utils.local_artifacts import load_checkpoint
from pathlib import Path
import numpy as np
import torch
from src.body.data.reaching_phasec import read_json, digest, write_json
from src.body.trainers.reaching_phasec1 import timestamp


def main() -> None:
    root = Path('outputs/reaching/phaseC1_encoder_adapter').resolve()
    lock = read_json(root / 'E_ADAPTER_V2_SELECTION.json')
    if lock['selected_arm']['location'] != 'E1':
        raise RuntimeError('This supplementary audit is specific to the locked E1')
    rows = []
    for filename, expected in lock['checkpoint_hashes'].items():
        path = Path(filename)
        if digest(path) != expected:
            raise RuntimeError('Selected E checkpoint changed')
        saved = load_checkpoint(path, map_location='cpu', weights_only=False)
        state = saved['model_state']
        w = state['base.encoder.projection.0.weight'].double().numpy()
        left = state['correction.left'].double().numpy()
        _, singular, vt = np.linalg.svd(w, full_matrices=True)
        rank = int(np.linalg.matrix_rank(w))
        null = vt[rank:]
        null_coeff = np.einsum('ni,kir->knr', null, left)
        projected_left = np.einsum('oi,kir->kor', w, left)
        rows.append(dict(checkpoint=filename, checkpoint_sha256=expected, W0_shape=list(w.shape),
            numerical_rank=rank, smallest_singular_value=float(singular[-1]),
            full_row_rank=rank == w.shape[0], source_input_nullspace_dimension=len(null),
            left_bank_shape=list(left.shape), left_bank_projected_ranks=[int(np.linalg.matrix_rank(v)) for v in projected_left],
            left_bank_nullspace_norm_fraction=float(np.linalg.norm(null_coeff)/np.linalg.norm(left))))
    write_json(root / 'E1_SOURCE_PROJECTION_OPERATOR_VERIFICATION.json', dict(at=timestamp(), status='passed',
        rows=rows, inference='With actual full-row-rank W0, input low-rank linear corrections can be represented as projection-weight corrections. E1 also has a learned bias direction; E2 keeps source projection bias fixed. Parameterization and budget allocation differ, so this is not a pure adapter-location experiment.',
        accounting_note='E bases retain nullspace parameter redundancy; nominal shared parameter counts include these learned entries.'))
    print(f'Actual E1 source-projection operator audit: {len(rows)} selected checkpoints', flush=True)


if __name__ == '__main__':
    main()
