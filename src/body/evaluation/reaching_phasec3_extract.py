"""GPU extraction of independently reset query timelines and frozen rollouts."""
from __future__ import annotations

from src.body.utils.local_artifacts import load_checkpoint
from pathlib import Path
import numpy as np
import torch
from src.body.data.reaching_phasec import digest,read_json,write_json
from src.body.data.reaching_phasec3 import PanelData,origins
from src.body.models.reaching_phasec3 import initial_source
from src.body.models.reaching_decoders import rollout_dynamics
from src.body.trainers.reaching_phasec3 import fit_path,window_indices,now


def atomic_npz(path: Path,**arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.npz.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle,**arrays)
    temporary.replace(path)


def timeline_lookup(timeline: np.ndarray,query_origins: np.ndarray,first_origin: int=106) -> np.ndarray:
    indices=np.asarray(query_origins,dtype=np.int64)-first_origin
    if indices.min()<0 or indices.max()>=len(timeline):
        raise ValueError('Query outside the independently extracted timeline')
    return timeline[indices]


@torch.inference_mode()
def extract_source(config: dict,data: PanelData,encoder: str,family: str,seed: int,
                   history_ms: int=400) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError('Formal encoder extraction requires the reserved GPU')
    root=Path(config['outputs']['phaseC3_root']).resolve()
    directory=fit_path(root,data.session,encoder,family,seed,history_ms)
    completed=read_json(directory/'FIT_COMPLETE.json')
    cp=directory/'best_checkpoint.pt'
    assert completed['checkpoint_sha256']==digest(cp)
    if family=='F' and history_ms==400:
        subset=read_json(root/'PERFORMANCE_MATCHED_SUBSET_LOCK.json')
        assert subset['status']=='locked' and subset['selection_split']=='validation'
    if history_ms==400:
        assert read_json(root/'TCN_SOURCE_SELECTION_LOCK.json')['status']=='locked'
    destination=directory/'extracted';destination.mkdir(exist_ok=True)
    done=destination/'EXTRACTION_COMPLETE.json'
    if done.exists():
        report=read_json(done)
        assert report['checkpoint_sha256']==digest(cp)
        assert report['extractor_sha256']==digest(Path(__file__))
        for path,expected in report['artifact_hashes'].items():
            assert digest(Path(path))==expected
        return report
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model=initial_source(encoder,family,seed,history_bins=history_ms//4).cuda().eval()
    saved=load_checkpoint(cp,map_location='cuda:0',weights_only=False);model.load_state_dict(saved['model'])
    batch=int(config['phaseC3']['extraction_batch_size']);hashes={}
    for name in ('train','validation','test'):
        path=destination/f'{name}_timeline.npz'
        split=data.aligned[name]
        x=torch.as_tensor(np.ascontiguousarray(split.spikes),device='cuda:0')
        timeline_origins=np.arange(106,len(split.spikes),dtype=np.int64)
        states=[];predictions=[]
        for offset in range(0,len(timeline_origins),batch):
            centers=torch.as_tensor(timeline_origins[offset:offset+batch],device='cuda:0')
            z=model.state(x[window_indices(centers,model.history_bins)])
            states.append(z.cpu().numpy());predictions.append(model.velocity_decoder(z).cpu().numpy())
        z=np.concatenate(states);prediction=np.concatenate(predictions)
        query=origins(config,split,step=1 if name=='test' else 4)
        atomic_npz(path,timeline_origins=timeline_origins,z=z,current_prediction=prediction,
            primary_origins=query,truth_normalized=split.velocity[timeline_origins],
            truth_mm_s=split.velocity_mm_s[timeline_origins],
            neural_times_s=split.neural_times_s[timeline_origins],
            behavior_times_s=split.behavior_times_s[timeline_origins],
            velocity_mean=data.stats.velocity_mean,velocity_std=data.stats.velocity_std,
            decoder_weight=model.velocity_decoder.weight.cpu().numpy(),
            decoder_bias=model.velocity_decoder.bias.cpu().numpy())
        hashes[str(path)]=digest(path)
        if name=='test' and family!='C':
            current=timeline_lookup(z,query);future_predictions=[];future_states=[]
            transition_steps=np.asarray([h//4 for h in config['phaseC3']['transition_horizons_ms']])
            for offset in range(0,len(query),batch):
                z0=torch.as_tensor(current[offset:offset+batch],device='cuda:0')
                if family=='D':
                    pred=torch.stack([head(z0) for head in model.future_heads],dim=1)
                else:
                    dense=rollout_dynamics(model.dynamics,z0,96)
                    future_states.append(dense[:,transition_steps-1].cpu().numpy())
                    pred=model.velocity_decoder(dense[:,np.asarray(model.horizons)-1])
                future_predictions.append(pred.cpu().numpy())
            arrays=dict(primary_origins=query,behavior_horizon_steps=np.asarray(model.horizons),
                future_prediction=np.concatenate(future_predictions))
            if family=='F':
                arrays.update(transition_horizon_steps=transition_steps,learned_z=np.concatenate(future_states))
            future_path=destination/'test_rollouts.npz';atomic_npz(future_path,**arrays)
            hashes[str(future_path)]=digest(future_path)
        print('EXTRACTED',data.session,encoder,family,seed,history_ms,name,len(z),flush=True)
        del x,states,predictions,z,prediction
    assert digest(cp)==completed['checkpoint_sha256']
    report=dict(status='completed',at=now(),checkpoint_sha256=digest(cp),extractor_sha256=digest(Path(__file__)),
        artifact_hashes=hashes,all_query_states_independent_fixed_windows=True,first_origin=106,
        validation_only_model_selection=True,device=torch.cuda.get_device_name(),tf32=False)
    write_json(done,report)
    del model,saved;torch.cuda.empty_cache()
    return report
