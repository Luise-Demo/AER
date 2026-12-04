"""Verify real GRU query reset, teacher history, and event-support overlap."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
import argparse
import copy
from pathlib import Path
import sys
import numpy as np
import torch

from src.body.data.odoherty_reaching import load_config, CausalWindowDataset
from src.body.data.reaching_phasec import SessionData, read_json, write_json, write_csv, digest
from src.body.evaluation.evaluate_m6_transition_attribution import _load_model
from src.body.models.reaching_decoders import DirectGRUDecoder, ReachingGRUEncoder
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching import set_seed

ROOT = Path('outputs/reaching/phaseC3_encoder_F_audit').resolve()
SOURCE = Path('outputs/reaching/dynamics_controls/indy_20160411_02/M1').resolve()
REPORTS = [Path('outputs/reaching/phaseC2_aer/PHASEC2_M3_M6_AND_AER_REPORT.md'),
    Path('outputs/reaching/phaseC1_encoder_adapter/PHASEC1_CONTEXT_GRU_AND_ENCODER_ADAPTER_REPORT.md'),
    Path('outputs/reaching/f_structural/REACHING_F_STRUCTURAL_STOCHASTIC_CHARACTERIZATION_REPORT.md'),
    Path('outputs/reaching/f_diagnostics/REACHING_F_TIMESCALE_AND_BEHAVIOR_DIAGNOSTIC_REPORT.md'),
    Path('REACHING_GRU_CONSISTENCY_AND_F_ATTRIBUTION_REPORT.md')]


def cases() -> list[tuple[str, int, Path]]:
    result = []
    for seed in (0, 1, 2):
        for arm in ('m3_no_dynamics', 'm6_nonlinear_future'):
            result.append((arm,seed,SOURCE/'latent'/arm/f'seed{seed}/best_checkpoint.pt'))
        result.append(('direct_future',seed,SOURCE/'direct_future_gru'/f'seed{seed}/best_checkpoint.pt'))
        result.append(('direct_current',seed,Path('outputs/reaching/phaseB/source_models/indy_20160411_02/M1/gru')/
                       f'seed{seed}/best_checkpoint.pt'))
    return result


def prepare(queue_name: str = 'semantics_v2') -> None:
    ROOT.mkdir(parents=True,exist_ok=True)
    config,_ = load_config(SOURCE/'resolved_config.yaml')
    config['outputs']['phaseC_root'] = str(ROOT)
    audit = read_json(Path('outputs/reaching/phaseC/provenance_audit.json'))
    data = SessionData(config,'indy_20160411_02',audit)
    dataset = CausalWindowDataset(data.aligned['train'],sequence_steps=100,future_steps=128)
    ids = np.arange(32,dtype=int)+1000
    batches = [dataset[int(i)] for i in ids]
    x = np.stack([b['x'].numpy() for b in batches])
    origins = np.asarray([int(b['center_index']) for b in batches])
    assert x.shape == (32,228,96)
    np.savez_compressed(ROOT/'semantics_inputs.npz',x=x,origins=origins,
        neural_times=data.aligned['train'].neural_times_s[origins],input_split=np.asarray('train'))
    overlap = []
    for origin in origins:
        first = np.arange(origin-99,origin+1)
        for h_ms in (4,16,32,64,128,192,256,384,400,424,428,512):
            second = first+h_ms//4
            shared = np.intersect1d(first,second)
            times = data.aligned['train'].neural_times_s
            left = (times[first[0]]-.028,times[first[-1]])
            right = (times[second[0]]-.028,times[second[-1]])
            duration = max(0.,min(left[1],right[1])-max(left[0],right[0]))
            # Integer micro-grid avoids float noise at a closed shared endpoint.
            raw_left = (int(first[0])*4-28,int(first[-1])*4)
            raw_right = (int(second[0])*4-28,int(second[-1])*4)
            raw_shared_ms = max(0,min(raw_left[1],raw_right[1])-max(raw_left[0],raw_right[0]))
            assert np.isclose(duration*1000,raw_shared_ms,atol=1e-6)
            assert len(shared) == max(0,100-h_ms//4)
            overlap.append(dict(origin=int(origin),horizon_ms=h_ms,shared_input_bins=len(shared),
                input_bin_overlap_fraction=len(shared)/100,raw_support_width_ms=424,
                raw_support_overlap_ms=raw_shared_ms,raw_closed_support_disjoint=raw_left[1]<raw_right[0],
                shared_endpoint_only=raw_left[1]==raw_right[0],measured_from_actual_indices=True))
    write_csv(ROOT/'WINDOW_OVERLAP_AUDIT.csv',overlap)
    # CPU only checks tensor contracts; formal checkpoint inference is GPU-only.
    model = ReachingGRUEncoder(96,64,64,16).eval()
    synthetic = torch.zeros(2,100,96)
    with torch.no_grad():
        assert model(synthetic).shape == (2,100,16)
    files = [p.resolve() for p in REPORTS]+[p.resolve() for _,_,p in cases()]
    files += [ROOT/'semantics_inputs.npz',ROOT/'WINDOW_OVERLAP_AUDIT.csv',
        ROOT/'PHASEC3_DESIGN_REVIEW.md',Path(__file__).resolve(),SOURCE/'resolved_config.yaml',
        Path('src/body/models/reaching_decoders.py').resolve(),Path('src/body/data/odoherty_reaching.py').resolve()]
    proof = dict(status='passed',at=timestamp(),cpu_shape_check=True,input_split='train',
                 formal_neural_inference=False,artifact_hashes={str(p):digest(p) for p in files})
    write_json(ROOT/'SEMANTICS_CPU_VERIFICATION.json',proof)
    write_json(ROOT/'queues'/queue_name/'FORMAL_RUN_READY.json',dict(tests_passed=True,
        artifact_hashes=proof['artifact_hashes'],cwd=str(Path.cwd().resolve()),
        command=[sys.executable,'-u','-m','src.scripts.audit_reaching_phasec3_semantics','--run']))
    print('Real train windows prepared; overlap and CPU shape checks passed.',flush=True)


@torch.no_grad()
def run() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('Checkpoint semantic validation must use an allocated GPU')
    set_seed(20260914,True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config,_ = load_config(SOURCE/'resolved_config.yaml')
    device = torch.device('cuda')
    with np.load(ROOT/'semantics_inputs.npz',allow_pickle=False) as data:
        x = torch.as_tensor(data['x'],device=device)
    window = x[:,:100]
    rows = []
    for arm,seed,path in cases():
        saved = load_checkpoint(path,map_location=device,weights_only=False)
        if arm.startswith('direct_'):
            state = saved['model_state']
            hidden_dim = int(state['encoder.gru.weight_hh_l0'].shape[1])
            projection_dim = int(state['encoder.projection.0.weight'].shape[0])
            steps = int(state['decoder.weight'].shape[0]//2-1)
            model = DirectGRUDecoder(96,projection_dim,hidden_dim,future_steps=steps).to(device)
            model.load_state_dict(state)
        else:
            model,_ = _load_model(path,config,arm=arm,input_dim=96,device=device)
        model.eval()
        original = copy.deepcopy(model.state_dict())
        hx_arguments = []
        handle = model.encoder.gru.register_forward_pre_hook(
            lambda module,args: hx_arguments.append(len(args)>1 and args[1] is not None))

        def forward(values: torch.Tensor) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
            hidden = []
            latent = []
            hook = model.encoder.gru.register_forward_hook(lambda module,args,out:hidden.append(out[0][:,99]))
            hookz = model.encoder.register_forward_hook(lambda module,args,out:latent.append(out[:,99]))
            result = model(values,current_index=99)
            hook.remove(); hookz.remove()
            prediction = result[:,0] if arm.startswith('direct_') else result['current_velocity']
            return hidden[0],latent[0],prediction

        singles = [forward(window[i:i+1]) for i in range(len(window))]
        ordered = tuple(torch.cat([item[j] for item in singles]) for j in range(3))
        shuffled = [None]*len(window)
        for i in reversed(range(len(window))):
            forward(torch.flip(window[i:i+1],dims=[1]))
            shuffled[i] = forward(window[i:i+1])
        reversed_result = tuple(torch.cat([item[j] for item in shuffled]) for j in range(3))
        batched = forward(window)
        differences = {}
        for j,name in enumerate(('hidden','z','prediction')):
            assert torch.equal(ordered[j],reversed_result[j]), f'Query history affects {arm}/{name}'
            print(arm,seed,name,'batch_max_abs',float((ordered[j]-batched[j]).abs().max()),flush=True)
            torch.testing.assert_close(ordered[j],batched[j],rtol=2e-6,atol=2e-6)
            differences[name+'_batch_max_abs'] = float((ordered[j]-batched[j]).abs().max())
        extended = forward(x[:,:196])
        altered = x[:,:196].clone(); altered[:,100:] += 10
        changed = forward(altered)
        for j in range(3):
            torch.testing.assert_close(batched[j],extended[j],rtol=2e-6,atol=2e-6)
            assert torch.equal(extended[j],changed[j]), 'Future input leaked into current state'
        model.train()
        training = forward(window)
        model.eval()
        for j in range(3):
            torch.testing.assert_close(training[j],batched[j],rtol=2e-6,atol=2e-6)
        assert not any(hx_arguments), 'Production forward explicitly carried hx'
        handle.remove()
        projection = model.encoder.projection(window)
        hidden0,hx = model.encoder.gru(projection[:1])
        carried,_ = model.encoder.gru(projection[1:2],hx)
        reset,_ = model.encoder.gru(projection[1:2])
        carry_delta = float((carried-reset).abs().max())
        assert carry_delta > 1e-7, 'Carry positive control was insensitive'
        old_teacher = model.encoder(x[:,:196])[:,195]
        fixed_teacher = model.encoder(x[:,96:196])[:,-1]
        teacher_delta = float((old_teacher-fixed_teacher).abs().max())
        assert all(torch.equal(value,model.state_dict()[key]) for key,value in original.items())
        rows.append(dict(model=arm,seed=seed,checkpoint=str(path.resolve()),checkpoint_sha256=digest(path),
            query_shape=list(window.shape),query_order_and_intervening_calls_bitwise_equal=True,
            production_passed_persistent_hx=False,current_independent_of_future_values=True,
            train_eval_close=True,carry_positive_control_max_abs=carry_delta,
            growing_vs_fixed_teacher_max_abs=teacher_delta,**differences))
    output = dict(status='passed',at=timestamp(),device=torch.cuda.get_device_name(),cases=rows,
        cuda_matmul_TF32=False,cudnn_TF32=False,deterministic_algorithms=True,
        persistent_query_hidden=False,teacher_growing_prefix_is_separate_semantics=True,
        required_terminology='window-recurrent temporal encoder',tolerance=dict(rtol=2e-6,atol=2e-6),
        artifact_hashes={str(ROOT/'semantics_inputs.npz'):digest(ROOT/'semantics_inputs.npz'),
                        str(ROOT/'SEMANTICS_CPU_VERIFICATION.json'):digest(ROOT/'SEMANTICS_CPU_VERIFICATION.json')})
    write_json(ROOT/'gru_hidden_state_numerical_audit.json',output)
    print('All12 formal GRU checkpoints passed reset/carry/causality semantic validation.',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--queue',default='semantics_v2')
    args = parser.parse_args()
    if args.prepare == args.run:
        parser.error('Choose exactly one of --prepare and --run')
    prepare(args.queue) if args.prepare else run()
