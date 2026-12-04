"""Bounded checks of pinned author code on a registered development session."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from .mpa import author_modules, make_snn, synthetic_native_check
from src.body.data.reaching_aer_benchmark.contracts import write_json, digest


def check_mpa(root):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    author_modules()
    from snn_baseline.dataset import load_primate_reaching_data
    from snn_baseline.loss import temporal_weighted_mse
    folds = json.loads((root/'manifests/five_folds.json').read_text())
    sid = min(r['session'] for r in folds if r['fold']==0 and r['animal']=='indy' and r['role']=='train')
    row = next(r for r in json.loads((root/'manifests/data_qc.json').read_text()) if r['session']==sid)
    path = Path(row['path'])
    data = load_primate_reaching_data(str(path.parent), path.name, download=False)
    # Original split indices are audited, not trusted to provide full support.
    def supported(indices):
        allowed = set(indices)
        return np.asarray([i for i in indices if i>=49 and all(j in allowed for j in range(i-49,i+1))])
    train, valid = supported(data['ind_train']), supported(data['ind_val'])
    x, y = data['samples'][:96], data['labels']
    model = make_snn(4)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    rng = np.random.default_rng(0)
    started = time.perf_counter()
    for step in range(20):
        ix = rng.choice(train,32,replace=False)
        bx = x[:,ix[:,None]+np.arange(-49,1)[None]].permute(1,0,2)
        optimizer.zero_grad(set_to_none=True)
        by = y[:,ix[:,None]+np.arange(-49,1)[None]].permute(1,0,2)
        loss = temporal_weighted_mse(model(bx), by, 50, torch.device('cpu'))
        if not torch.isfinite(loss):
            raise FloatingPointError('Native SNN training failed')
        loss.backward(); optimizer.step()
    model.eval()
    ix = valid[np.linspace(0,len(valid)-1,min(128,len(valid))).astype(int)]
    with torch.no_grad():
        bx = x[:,ix[:,None]+np.arange(-49,1)[None]].permute(1,0,2)
        val = (model(bx)[:, :, -1]-y[:,ix].T).square().mean().item()
    output = root/'runs/native_mpa_check'
    output.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(), output/'technical_snn.pt')
    write_json(output/'result.json', dict(status='bounded_author_training_check_passed',
        session=sid, seed=0, role='fold0_development_train', updates=20, batch_size=32,
        elapsed_s=time.perf_counter()-started, native_validation_mse=val,
        native_label='author_cursor_gradient_per_sample_no_divide_by_seconds',
        native_input='author_binary_OR_4ms', native_history_ms=200,
        native_m1_wrapper='first96_after_QC_M1_registry_check; author loader returns192 includingS1',
        outer_test_scores_read=False, paper_performance_reproduction=False,
        full_development_file_behavior_loaded=True,
        additional_development_label_seconds=row['metadata']['recording_end_s']-row['metadata']['recording_start_s'],
        checkpoint_not_reused_for_formal_training=True, source_sha256=digest(path),
        operator_checks=synthetic_native_check()), exclusive=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    check_mpa(parser.parse_args().root)
