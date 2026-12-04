import copy
import json

import h5py
import numpy as np
import pytest
import torch

from src.body.data.dandi_reaching import NWBNeuralReader, NeuralQuery, nwb_behavior_at
from src.body.data.reaching_aer_benchmark.contracts import AccessLedger, NeuralContext, seal
from src.body.models.dandi_aer import BatchedTemporalContextEncoder, MomentOnlyAdapter, batch_context_encoders
from src.body.models.reaching_aer_benchmark import current_model
from src.body.models.reaching_context_adaptation import TemporalContextEncoder
from src.scripts.run_dandi_aer_validation import SPLITS


@pytest.fixture
def nwb(tmp_path):
    p = tmp_path/'synthetic.nwb'
    with h5py.File(p, 'w') as f:
        f['general/subject/subject_id'] = np.bytes_('synthetic')
        e = f.create_group('general/extracellular_ephys/electrodes')
        e['group_name'] = np.array(['electrode_group_M1']*96, dtype='S')
        e['label'] = np.array([f'A{i:02}' for i in range(96)], dtype='S')
        e['bank'] = np.array(['A']*96, dtype='S')
        e['pin'] = np.arange(96)
        f['units/electrodes'] = [0, 0, 2]
        f['units/electrodes_index'] = [1, 2, 3]
        f['units/spike_times'] = [.01,.02,.028,1.,59.,70., .02,.025,2.,71., .015,59.5,72.]
        f['units/spike_times_index'] = [6,10,13]
        t = np.arange(32001)/100
        g = f.create_group('processing/behavior/Velocity/cursor_vel')
        g['timestamps'] = t
        g['data'] = np.column_stack((t,-t))
        g['data'].attrs['unit'] = 'cm/s'
        f['intervals/trials/start_time'] = [0.,58.,65.,175.,185.,235.,245.,298.]
        f['intervals/trials/stop_time'] = [10.,64.,70.,182.,190.,242.,250.,302.]
        f['intervals/trials/go_cue_time'] = [2.,60.,67.,177.,187.,237.,247.,300.]
    return p


def reader(p, tmp_path, role='train', lock=None):
    return NWBNeuralReader(p, AccessLedger(tmp_path/'ledger.jsonl', {p.stem:role}, 'test', lock))


def test_nwb_electrode_union_and_closed_count(nwb, tmp_path):
    r = reader(nwb,tmp_path)
    x = r.counts(np.array([.028,.032]), allowed=(0.,1.), purpose='unit_test')
    assert x[0,0] == 4  # .02 belongs to two sorted units, counted once on this electrode.
    assert x[0,2] == 1
    assert np.count_nonzero(x[:,1]) == 0
    with pytest.raises(PermissionError):
        r.counts(np.array([.028]), allowed=(.01,1.), purpose='bad_boundary')


def test_full_trial_exclusion_and_history(nwb,tmp_path):
    r=reader(nwb,tmp_path)
    ends,allowed=r.query_endpoints(60,300)
    assert allowed == (64.,298.)
    assert (r.contract.neural_support(ends)[:,0] > 64.).all()
    q=NeuralQuery(r,ends,allowed,'cpu')
    assert q.batch([0,len(ends)-1]).shape == (2,100,96)
    y,support=nwb_behavior_at(r,ends,allowed=allowed,purpose='source_unit_test')
    np.testing.assert_allclose(y[:,0],(ends+.05)*10,rtol=1e-6)
    np.testing.assert_allclose(y[:,1],-(ends+.05)*10,rtol=1e-6)
    assert support.max() < 298


def test_target_behavior_requires_lock_and_score(nwb,tmp_path):
    r=reader(nwb,tmp_path,role='test')
    r.context(60)  # neural context requires no behavioral capability.
    with pytest.raises(PermissionError):
        nwb_behavior_at(r,np.array([65.]),allowed=(0.,320.),purpose='score')
    artifact=tmp_path/'model.txt';artifact.write_text('sealed source model')
    lock=tmp_path/'lock.json';seal(lock,'final_model',[artifact])
    r=reader(nwb,tmp_path,role='test',lock=lock)
    with pytest.raises(PermissionError):
        nwb_behavior_at(r,np.array([65.]),allowed=(0.,320.),purpose='context')
    y,_=nwb_behavior_at(r,np.array([65.]),allowed=(0.,320.),purpose='score')
    assert y[0,0] == pytest.approx(650.5)


def test_context_ignores_future_spikes_and_all_behavior(nwb,tmp_path):
    before=reader(nwb,tmp_path).context(60)
    with h5py.File(nwb,'r+') as f:
        f['units/spike_times'][5]=75.
        f['processing/behavior/Velocity/cursor_vel/data'][:]=np.nan
    after=reader(nwb,tmp_path).context(60)
    assert all(torch.equal(a,b) for a,b in zip(before.chunks,after.chunks))


def test_batched_context_output_and_gradient_equivalence():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    original=TemporalContextEncoder(16,8).double()
    batched=copy.deepcopy(original)
    batched.__class__=BatchedTemporalContextEncoder
    x=[torch.randn(n,16,dtype=torch.double,requires_grad=True) for n in (130,130,57)]
    xx=[t.detach().clone().requires_grad_() for t in x]
    a,b=original(x),batched(xx)
    torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-12)
    a.square().sum().backward();b.square().sum().backward()
    for u,v in zip(original.parameters(),batched.parameters()):
        torch.testing.assert_close(u.grad,v.grad,rtol=1e-10,atol=1e-12)
    for u,v in zip(x,xx):
        torch.testing.assert_close(u.grad,v.grad,rtol=1e-10,atol=1e-12)


def context(shift=0.):
    return NeuralContext(tuple(torch.rand(n,96)+shift for n in (180,130)),np.array([[0.,1.],[1.,2.]]),
                         (np.arange(180)/180,np.arange(130)/130+1),2.,'synthetic')


@pytest.mark.parametrize('mode',['fixed_gate','gate_only'])
def test_pure_gate_never_changes_base_or_adds_operator(mode):
    torch.set_num_threads(2)
    model=batch_context_encoders(MomentOnlyAdapter(current_model(),dict(neural_mean=[.2]*96,neural_std=[1.]*96),mode))
    before={k:v.clone() for k,v in model.base.state_dict().items()}
    assert all(not p.requires_grad for p in model.base.parameters())
    assert not any('basis' in k or 'operator' in k for k,_ in model.named_parameters())
    params=[p for p in model.parameters() if p.requires_grad]
    if mode=='fixed_gate':
        assert sum(p.numel() for p in params)==1
    opt=torch.optim.Adam(params,lr=.01)
    ref,target=context(),context(.3)
    for _ in range(2):
        opt.zero_grad()
        p=model.infer(ref,target)
        prediction=model.predict(torch.rand(3,100,96),p)
        (prediction.square().mean()+model.parameter_penalty(p)).backward()
        assert all(p.grad is None for p in model.base.parameters())
        opt.step()
    assert all(torch.equal(v,model.base.state_dict()[k]) for k,v in before.items())
    with pytest.raises(TypeError):
        model.infer(ref,{'chunks':target.chunks,'labels':torch.ones(3,2)})


def test_j_only_held_out_and_dates_disjoint():
    assert not SPLITS['J']['train'] and not SPLITS['J']['validation']
    assert len(SPLITS['J']['test'])==3
    for roles in SPLITS.values():
        dates=[d for values in roles.values() for d in values]
        assert len(dates)==len(set(dates))
