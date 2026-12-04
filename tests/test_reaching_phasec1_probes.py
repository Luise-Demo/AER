"""Numerical and leakage controls for Phase C.1 diagnostic measurements."""
from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.body.evaluation.reaching_phasec1_probes import (
    SourceProjection, fit_ridge, predict_ridge, mean_r2, effective_rank,
    linear_cka, procrustes_residual, behavior_geometry, behavior_bins,
    temporal_summary, support_block_ids, session_means, paired_stats, add_bh,
)
from src.body.evaluation.run_reaching_phasec1_diagnostics import (
    canonical_blocks, select_restricted_winners, extract,
)
from src.body.evaluation.report_reaching_phasec1_part_a import diagnostic_comparisons, choose_part_b_priority
from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_decoders import DirectGRUDecoder
from src.body.models.reaching_phasec1_gru import RestrictedContextGRU


class DiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)

    def test_source_transform_and_ridge_reject_heldout_fit(self) -> None:
        x = self.rng.normal(size=(300,32))
        with self.assertRaises(PermissionError):
            SourceProjection.fit(x,16,role='fold_test')
        projection = SourceProjection.fit(x,16,role='source_train')
        z = projection.transform(x)
        np.testing.assert_allclose(np.cov(z,rowvar=False,bias=True),np.eye(16),atol=1e-12)
        before = {k:v.copy() for k,v in projection.arrays().items()}
        projection.transform(x*100+30)
        for key,value in before.items():
            np.testing.assert_array_equal(value,projection.arrays()[key])
        weights = self.rng.normal(size=(16,2))
        y = z@weights + np.asarray([2.,-4.])
        with self.assertRaises(PermissionError):
            fit_ridge(z,y,.01,role='validation')
        fitted = fit_ridge(z,y,1e-8,role='source_train')
        self.assertGreater(mean_r2(y,predict_ridge(z,fitted)),.999999)

    def test_cka_and_procrustes_known_rotation(self) -> None:
        x = self.rng.normal(size=(24,16))
        rotation,_ = np.linalg.qr(self.rng.normal(size=(16,16)))
        y = 7*x@rotation+3
        self.assertAlmostEqual(linear_cka(x,y),1.,places=12)
        self.assertLess(procrustes_residual(x,y),1e-7)
        self.assertAlmostEqual(linear_cka(x,np.column_stack([y,np.zeros((24,8))])),1.,places=12)
        self.assertLess(linear_cka(x,self.rng.normal(size=x.shape)),.8)
        with self.assertRaises(ValueError):
            procrustes_residual(x,y[:,:8])

    def test_geometry_identical_and_known_translation(self) -> None:
        angles = np.repeat(np.linspace(-np.pi,np.pi,9)[:-1]+np.pi/8,360)
        speeds = np.tile(np.repeat([.2,1.,3.],120),8)
        velocity = np.column_stack((np.cos(angles),np.sin(angles)))*speeds[:,None]
        x = self.rng.normal(size=(len(angles),16))
        edges = np.asarray([.5,2.])
        equal, arrays = behavior_geometry(x,velocity,x.copy(),velocity,speed_edges=edges)
        self.assertTrue(equal['behavior_conditioned_reliable'])
        self.assertEqual(equal['behavior_conditioned_bins_used'],24)
        self.assertEqual(equal['mean_mismatch_rms'],0.)
        self.assertEqual(equal['covariance_mismatch'],0.)
        translated,_ = behavior_geometry(x,velocity,x+2*x.std(0),velocity,speed_edges=edges)
        self.assertAlmostEqual(translated['mean_mismatch_rms'],2.,places=12)
        self.assertLess(translated['covariance_mismatch'],1e-12)
        self.assertEqual(arrays['bin_counts'].shape,(24,2))
        scarce,_ = behavior_geometry(x[:50],velocity[:50],x[:50],velocity[:50],speed_edges=edges)
        self.assertFalse(scarce['behavior_conditioned_reliable'])
        self.assertTrue(np.isnan(scarce['mean_mismatch_rms']))

    def test_rank_and_temporal_gaps(self) -> None:
        x = np.column_stack((np.arange(100),2*np.arange(100),-np.arange(100)))
        self.assertAlmostEqual(effective_rank(x),1.,places=12)
        origins = np.asarray([100,104,1000,1004])
        states = np.asarray([[0.,0.],[1.,1.],[100.,100.],[101.,101.]])
        result = temporal_summary(states,origins,step=4)
        self.assertEqual(result['temporal_pairs'],2)
        self.assertEqual(result['temporal_step_ms'],16)
        self.assertEqual(result['increment_rms'],1.)
        with self.assertRaises(ValueError):
            temporal_summary(states,origins[::-1],step=4)
        np.testing.assert_array_equal(support_block_ids(np.asarray([100,106,888,889,1106])),[-1,0,0,-1,1])

    def test_seed_aggregation_does_not_overweight_extra_repeats(self) -> None:
        common = dict(fold_id='fold1',session_id='indy_20160927_01',method='a',
                      context_seconds=60,context_style='random',horizon_ms=0)
        frame = pd.DataFrame([dict(**common,seed=0,mean_r2=0.) for _ in range(9)] +
                             [dict(**common,seed=1,mean_r2=1.),dict(**common,seed=2,mean_r2=2.)])
        result = session_means(frame)
        self.assertEqual(result.iloc[0].mean_r2,1.)
        self.assertEqual(result.iloc[0].seed_count,3)

    def test_pairing_is_by_session_and_bh_is_monotonic(self) -> None:
        a = pd.DataFrame(dict(fold_id=['fold1']*4,session_id=['indy_20160927_01','indy_20160927_02',
            'indy_20160930_01','indy_20161005_01'],mean_r2=[.2,.4,.3,.5]))
        b = a.iloc[::-1].copy(); b['mean_r2'] -= .1
        result = paired_stats(a,b,samples=200)
        self.assertEqual(result['n_dates'],3)
        self.assertAlmostEqual(result['mean_delta'],.1)
        self.assertAlmostEqual(result['ci_low'],.1)
        self.assertEqual(result['fraction_improved'],1.)
        with self.assertRaises(ValueError):
            paired_stats(a,b.iloc[:3],samples=200)
        with self.assertRaises(ValueError):
            paired_stats(pd.concat([a,a]),b,samples=200)
        records = [dict(wilcoxon_p=.04),dict(wilcoxon_p=.001),dict(wilcoxon_p=.02)]
        add_bh(records)
        np.testing.assert_allclose([r['bh_q'] for r in records],[.04,.003,.03])

    def test_canonical_blocks_have_disjoint_raw_support(self) -> None:
        origins = np.arange(106,3600,4)
        x = self.rng.normal(size=(len(origins),16))
        target = dict(origins=origins,auxiliary_layer=x)
        spec = dict(raw_block_steps=1000,query_stride=4,canonical_blocks_per_session=3,common_probe_dimension=16)
        arrays,_,records = canonical_blocks(target,dict(common_scores=x),spec,dict(group_id='indy_20160927_01'))
        self.assertEqual(len(arrays),3)
        self.assertEqual(len({len(a) for a in arrays}),1)
        for array,row in zip(arrays,records):
            left = row['source_index']-106
            right = row['source_index']+4*(len(array)-1)+111
            self.assertGreaterEqual(left,row['raw_block_start'])
            self.assertLess(right,row['raw_block_start']+1000)

    def test_restricted_selection_keeps_current_future_separate(self) -> None:
        rows = []
        for seed in range(3):
            for i in range(11):
                for kind,horizons in [('current',[0]),('future',[0,128,256])]:
                    for path,dof in [('observation_only',1),('projection_only',11)]:
                        for horizon in horizons:
                            value = float((kind=='current' and path=='projection_only') or
                                          (kind=='future' and path=='observation_only' and horizon>0))
                            rows.append(dict(fold_id='fold1',session_id=f'indy_20160927_{i:02d}',seed=seed,
                                method=f'gru_{kind}_{path}_{dof}',context_seconds=60,context_style='first',
                                horizon_ms=horizon,mean_r2=value))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            pd.DataFrame(rows).to_csv(root/'context_gru_restricted_variants.csv',index=False)
            winners = select_restricted_winners(root)
            self.assertEqual(winners['selected']['current'],'gru_current_projection_only_11')
            self.assertEqual(winners['selected']['future'],'gru_future_observation_only_1')

    def test_extraction_preserves_current_causality_and_sealed_resume(self) -> None:
        torch.manual_seed(42)
        model=RestrictedContextGRU(DirectGRUDecoder(96,16,16),
            dict(neural_mean=np.zeros(96),neural_std=np.ones(96)),6)
        model.eval()
        context=NeuralContext((torch.randn(120,96),),np.asarray([[0,127]]),.508)
        raw=torch.randn(12,196,96)
        truth=torch.randn(12,97,2)
        origins=np.arange(106,154,4)
        def query(split,subset,device):
            indices=np.searchsorted(origins,subset)
            return raw[indices].to(device),truth[indices].to(device)
        data=SimpleNamespace(session='synthetic',query=query)
        exp=SimpleNamespace(device=torch.device('cpu'),spec=dict(evaluation_batch_size=4),
            fold='synthetic',reference=context)
        def episode(*args):
            Path(args[-1]).write_text('synthetic indices')
            return context,origins
        exp.episode=episode
        arm=dict(id='synthetic',family='gru')
        spec=dict(probe_horizons_ms=[0,64,128,256],query_stride=4)
        with tempfile.TemporaryDirectory() as name:
            directory=Path(name)
            first=extract(exp,model,arm,data,60,'test',directory,'test_hash',spec)
            second=extract(exp,model,arm,data,60,'test',directory,'test_hash',spec)
            np.testing.assert_array_equal(first['current'],second['current'])
            with torch.no_grad():
                p=model.infer(context,context)
                expected=model.representation(raw[:,:100],p)[:,99].numpy()
            np.testing.assert_allclose(first['current'],expected,rtol=2e-6,atol=2e-7)
            self.assertEqual(first['teacher_next'].shape,(12,16))
            with self.assertRaises(RuntimeError):
                extract(exp,model,arm,data,60,'test',directory,'changed_hash',spec)

    def test_geometry_stats_require_jointly_reliable_three_seed_sessions(self) -> None:
        rows=[]
        methods=['gru_current_full_11','gru_future_full_11','old_oe',
                 'frozen_gru_current','frozen_gru_future','frozen_m6']
        for method in methods:
            for day in range(1,5):
                for seed in range(3):
                    for horizon in [0,64,128,256]:
                        rows.append(dict(method=method,fold_id='fold1',session_id=f'indy_201609{day:02d}_01',
                            seed=seed,horizon_ms=horizon,context_seconds=60,context_style='first',
                            source_linear_probe_r2=.5 if method.startswith('gru_') else .2,
                            mean_mismatch_rms=1.,covariance_mismatch=1.,
                            behavior_conditioned_reliable=not(method=='old_oe' and day==1 and seed==2)))
        result=diagnostic_comparisons(pd.DataFrame(rows),samples=20,seed=4)
        record=next(r for r in result if r['method_a']=='gru_current_full_11' and
            r['method_b']=='old_oe' and r['value']=='covariance_mismatch')
        self.assertEqual(record['n_sessions'],3)
        self.assertEqual(record['mean_delta'],0.)
        self.assertEqual(record['evidence'],'insufficient_evidence')

    def test_primary_with_o_priority_uses_conditional_projection_contribution(self) -> None:
        # Projection alone may fail while the joint O+projection model succeeds.
        full,observation_only,projection_only,old_oe=.40,.21,.15,.24
        self.assertLess(projection_only,old_oe)
        self.assertEqual(choose_part_b_priority(.21,full-observation_only,.14,.003)[0],'E2')
        self.assertEqual(choose_part_b_priority(.21,full-observation_only,-.01,.10)[0],'E6')
        self.assertEqual(choose_part_b_priority(-.02,full-observation_only,.14,.003)[0],'E6')


if __name__ == '__main__':
    unittest.main()
