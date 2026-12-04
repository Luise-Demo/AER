"""Post-seal verification on the first registered target in each part, without labels."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from src.body.data.reaching_aer_benchmark.io import NeuralReader
from src.body.models.indy_diagnostic_adapters import make_adapter
from src.body.models.reaching_aer_benchmark import current_model
from src.scripts.indy_context_calibration.common import (
    ARCH, D, O, ROOT, SOURCES, TC, AccessLedger, cuda, dataset, digest, pred_path,
    protocol, read, rel, resources, tensor_hash, timestamp, write_json,
)
from src.scripts.indy_context_calibration.model import CalibrationAER
from src.scripts.indy_context_calibration.train import last_weights, stats_tensors


def blocks(reader, ends, part, device):
    last_block = len(ends)//384 - 1
    for block in (0, last_block//2, last_block):
        offset = block*384
        selected = ends[offset:offset+384]
        ticks = np.rint((selected-reader.start)/.004).astype('int64')
        first = ticks[0]-99
        clock = np.arange(first,ticks[-1]+1)
        physical = reader.start + (clock*.004 if part=='A' else clock*4/1000)
        raw = reader.counts(physical, allowed=(reader.start+60,reader.stop), purpose='independent_gpu_replay')
        indices = ticks[:,None]-first + np.arange(-99,1)
        yield offset, torch.from_numpy(raw[indices]).to(device)


def check(out, part, job, sid, model, states, values, neural, q, model_path, device):
    state_before=tensor_hash(model.state_dict())
    _,_,ym,ys=stats_tensors(values,device)
    expected={}
    result=[]
    for key in states:
        path=pred_path(out,part,job,sid,key)
        contract=read(path.with_suffix('.json'))
        assert digest(path)==contract['sha256']
        assert digest(model_path)==contract['contract']['checkpoint_file_sha256']
        with np.load(path) as f:
            np.testing.assert_array_equal(q,f['endpoints_s'])
            expected[key]=f['prediction']
    for offset,x in blocks(neural,q,part,device):
        # Select exactly the same physical windows in a different batch order and size.
        perm=np.random.default_rng(20261013+offset).permutation(len(x))[:31]
        for key,p in states.items():
            is_zero=key.endswith('.zero')
            atol,rtol=(.001,1e-5) if is_zero else (.01,1e-4)
            code_before=tensor_hash({'code':p.a_e,'alpha':p.alpha_o,**p.operators})
            pred=(model.predict(x,p)*ys+ym).cpu().numpy()
            reordered=(model.predict(x[perm],p)*ys+ym).cpu().numpy()
            ref=expected[key][offset:offset+len(x)]
            np.testing.assert_allclose(pred,ref,atol=atol,rtol=rtol)
            np.testing.assert_allclose(reordered,ref[perm],atol=atol,rtol=rtol)
            assert code_before==tensor_hash({'code':p.a_e,'alpha':p.alpha_o,**p.operators})
            result.append(dict(part=part,job=job,session=sid,key=key,checkpoint=rel(model_path),offset=offset,batch=384,reordered=31,
                               full_max_mm_s=float(np.abs(pred-ref).max()),reordered_max_mm_s=float(np.abs(reordered-ref[perm]).max()),atol=atol,rtol=rtol))
    assert state_before==tensor_hash(model.state_dict())
    return result


@torch.no_grad()
def verify(out):
    lock=protocol(out)
    assert read(out/'predictions_sealed.json')['protocol']==lock and read(out/'queue/verified_delivery.json')['status']=='complete'
    directory=out/'delivery';directory.mkdir(exist_ok=True)
    cfg=read(out/'config.json');job=next(j for j in read(out/'A/jobs.json') if j['seed']==0 and j['fold']==0)
    records=[];costs={}
    for part in ('A','B'):
        dev=cuda(part=='B');start=time.perf_counter()
        sources=job['train'] if part=='A' else SOURCES
        sid=job['test'][0] if part=='A' else cfg['targets'][0]
        roles={**dict.fromkeys(sources,'train'),sid:'test'}
        ledger=AccessLedger(directory/f'{part}_gpu_replay_access.jsonl',roles,part+'_postseal_gpu_check')
        reader=NeuralReader(dataset(sid),TC,ledger)
        ref=NeuralReader(dataset(sources[0]),TC,ledger).context(32).to(dev)
        context=reader.context(60).to(dev)
        q=np.load(out/part/'endpoints'/f'{sid}.npy')
        if part=='A':
            jid=job['id'];task=O/'runs/core'/jid
            stats=read(task/'normalization.json');base=current_model()
            base.load_state_dict(torch.load(task/'base/best.pt',map_location='cpu',weights_only=False)['model'])
            for name in ARCH:
                cp=D/'runs'/jid/name/'best.pt';m=make_adapter(base,stats,name[4:]).to(dev)
                m.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);m.eval().requires_grad_(False)
                p=m.infer(ref,context);gate='native' if name==ARCH[0] else 'one'
                states={f'{name}.{gate}.day':p, f'{name}.one.zero':m.intervene(p,code=torch.zeros_like(p.a_e),gate=1.)}
                records.extend(check(out,part,jid,sid,m,states,stats,reader,q,cp,dev))
        else:
            jid='seed0';task=out/'B/models'/jid;stats=read(task/'normalization.json');base=current_model().to(dev)
            base_rec=last_weights(base,task/'base',2000,dev);base.eval();bh=base_rec['weights_sha256']
            for g,group,gate in [(5,'G5_fixed_self_mask','one'),(6,'G6_joint_self_mask','native')]:
                cp=task/'n6'/group/'last.pt';m=CalibrationAER(base,stats,g).to(dev);last_weights(m,cp.parent,1000,dev);m.eval().requires_grad_(False)
                ref_features=m.features(ref,sources[0],bh);p=m.state(ref_features,m.features(context,sid,bh))
                states={f'n6.{group}.{gate}.day':p}
                if g==5:
                    source_codes=[]
                    for s in sources:
                        c=NeuralReader(dataset(s),TC,ledger).context(60).to(dev)
                        source_codes.append(m.state(ref_features,m.features(c,s,bh)).a_e)
                    for code,v in [('mean',torch.stack(source_codes).mean(0)),('wrong',source_codes[0]),('zero',torch.zeros_like(p.a_e))]:
                        states[f'n6.{group}.one.{code}']=m.intervene(p,code=v,gate=1.)
                records.extend(check(out,part,jid,sid,m,states,stats,reader,q,cp,dev))
        costs[part]=resources(start)
    result=dict(status='passed',utc=timestamp(),sampling='seed 0, first test session, first/middle/last full 384-row block per part',
                protocol_sha256=lock,target_label_reads=0,target_gradient_steps=0,resources=costs,checks=records,script_sha256=digest(Path(__file__)))
    write_json(directory/'gpu_replay.json',result)
    print(f'Passed {len(records)} block/condition pairs; max absolute error {max(r["reordered_max_mm_s"] for r in records):.8g} mm/s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',default='20261125');args=parser.parse_args()
    verify(ROOT/'outputs/reaching'/('indy_context_calibration_'+args.run_id))
