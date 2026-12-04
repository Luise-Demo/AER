"""True reset-window history, support guards, and train-only probe fitting."""
import unittest
import numpy as np
import tempfile
from pathlib import Path
from src.body.data.reaching_phasec import write_json
from src.body.evaluation.reaching_phasec3_extract import atomic_npz
from src.body.trainers.reaching_phasec3 import fit_path
from src.body.evaluation.reaching_phasec3_extract import timeline_lookup
from src.body.evaluation.reaching_phasec3_diagnostics import (history_design,shuffle_past,
    fit_state_transforms,transform_state,ridge_select,paired_state_metrics,training_sample)
from src.body.evaluation.reaching_phasec3_diagnostics import diagnose_current,behavior_rows
from src.body.evaluation.reaching_phasec3_flow_diagnostics import diagnose_flow
from src.body.evaluation.reaching_phasec1_probes import predict_ridge


class DiagnosticsContracts(unittest.TestCase):
    def test_history_uses_independent_query_axis(self):
        z=np.repeat(np.arange(106,506)[:,None],16,axis=1)
        origins=np.asarray([109,211])
        history=history_design(z,origins,4).reshape(2,4,16)
        np.testing.assert_array_equal(history[:,:,0],origins[:,None]-np.arange(4))
        with self.assertRaises(ValueError):
            timeline_lookup(z,np.asarray([105]))
        with self.assertRaises(ValueError):
            timeline_lookup(z,np.asarray([506]))

    def test_whitening_train_only_and_psd(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(3000,16))@rng.normal(size=(16,16))
        with self.assertRaises(PermissionError):
            fit_state_transforms(x,role='test')
        fit=fit_state_transforms(x,role='train')
        white=transform_state(x,fit,'train_whitened')
        np.testing.assert_allclose(np.cov(white,rowvar=False),np.eye(16),atol=1e-8)
        metrics=paired_state_metrics(x,x,x.mean(0))
        self.assertAlmostEqual(metrics['autocorrelation_mean'],1.)
        self.assertEqual(metrics['displacement_mean'],0.)

    def test_shuffle_keeps_current_and_joint_past(self):
        x=np.arange(100*64).reshape(100,64)
        shuffled=shuffle_past(x,3)
        np.testing.assert_array_equal(shuffled[:,:16],x[:,:16])
        self.assertFalse(np.array_equal(shuffled[:,16:],x[:,16:]))
        self.assertEqual(set(map(tuple,shuffled[:,16:])),set(map(tuple,x[:,16:])))

    def test_probe_validation_selection_and_sample_guard(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(1000,16));y=x[:,:3]
        weights,alpha,records=ridge_select(x[:700],y[:700],x[700:850],y[700:850],[.1,1.,10.,100.])
        self.assertEqual(alpha,.1);self.assertEqual(len(records),4)
        self.assertLess(np.mean((predict_ridge(x[850:],weights)-y[850:])**2),.02)
        origins=np.arange(109,10000,4);selected=training_sample(origins,500)
        self.assertEqual(len(selected),500);self.assertTrue(set(selected)<=set(origins))

    def test_complete_synthetic_diagnostic_artifacts(self):
        with tempfile.TemporaryDirectory(prefix='phasec3_contract_') as temporary:
            root=Path(temporary)
            config={'outputs':{'phaseC3_root':str(root)},'phaseC3':{
                'diagnostic_train_max_samples':300,'latent_diagnostic_horizons_ms':[4,128,400,428,512],
                'history_probe_lengths':[1,2,4],'ridge_alphas':[.1,1.,10.,100.],'canonical_block_steps':1000}}
            source=fit_path(root,'synthetic','GRU','C',0,400);directory=source/'extracted'
            directory.mkdir(parents=True)
            rng=np.random.default_rng(43)
            for split in ('train','validation','test'):
                ix=np.arange(106,4000);z=rng.normal(size=(len(ix),16)).astype('float32')
                query=np.arange(109,3872,1 if split=='test' else 4)
                atomic_npz(directory/f'{split}_timeline.npz',timeline_origins=ix,z=z,
                    primary_origins=query,current_prediction=z[:,:2],truth_normalized=z[:,:2],truth_mm_s=z[:,:2],
                    neural_times_s=ix*.004,behavior_times_s=ix*.004+.05,velocity_mean=np.zeros(2),
                    velocity_std=np.ones(2),decoder_weight=np.eye(16)[:2],decoder_bias=np.zeros(2))
            write_json(directory/'EXTRACTION_COMPLETE.json',dict(status='completed',checkpoint_sha256='synthetic'))
            report=diagnose_current(config,'synthetic','GRU',0)
            self.assertEqual(report['status'],'completed')
            self.assertEqual(behavior_rows(directory,{'family':'C'})[0]['mean_r2'],1.)
            repeat=diagnose_current(config,'synthetic','GRU',0)
            self.assertEqual(report,repeat)

    def test_flow_diagnostics_coordinate_controls(self):
        import pandas as pd
        with tempfile.TemporaryDirectory(prefix='phasec3_flow_contract_') as temporary:
            root=Path(temporary);config={'outputs':{'phaseC3_root':str(root)},
                'phaseC3':{'diagnostic_train_max_samples':500}}
            source=fit_path(root,'synthetic','TCN','F',0,400);directory=source/'extracted'
            directory.mkdir(parents=True);rng=np.random.default_rng(64);ix=np.arange(106,3000)
            for split in ('train','test'):
                z=rng.normal(size=(len(ix),16)).astype('float32');query=np.arange(109,2800)
                atomic_npz(directory/f'{split}_timeline.npz',timeline_origins=ix,z=z,
                    primary_origins=query,current_prediction=z[:,:2],truth_normalized=z[:,:2],truth_mm_s=z[:,:2],
                    neural_times_s=ix*.004,behavior_times_s=ix*.004+.05,velocity_mean=np.zeros(2),
                    velocity_std=np.ones(2),decoder_weight=np.eye(16)[:2],decoder_bias=np.zeros(2))
            horizons=np.asarray([1,4,8,16,32,48,64,96]);current=timeline_lookup(z,query)
            learned=current[:,None]+rng.normal(size=(len(query),len(horizons),16))*.1
            atomic_npz(directory/'test_rollouts.npz',primary_origins=query,
                transition_horizon_steps=horizons,learned_z=learned)
            write_json(directory/'EXTRACTION_COMPLETE.json',dict(status='completed',checkpoint_sha256='synthetic'))
            report=diagnose_flow(config,'synthetic','TCN',0);self.assertEqual(report['status'],'completed')
            rows=pd.read_csv(source/'diagnostics'/'explicitF_transition_diagnostics.csv')
            self.assertEqual(len(rows),24)
            raw=rows[rows.normalization.eq('raw')].behavior_step_ratio.to_numpy()
            for mode in ('train_standardized','train_whitened'):
                np.testing.assert_allclose(raw,rows[rows.normalization.eq(mode)].behavior_step_ratio,atol=1e-12)


if __name__=='__main__':
    unittest.main()
