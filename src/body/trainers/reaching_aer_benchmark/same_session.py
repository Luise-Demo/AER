"""Post-lock Loco within-session supervised references, in a separate result table."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
import joblib

from src.body.data.reaching_aer_benchmark.contracts import AccessLedger, TimeContract, digest, identity, verify_seal, write_json
from src.body.data.reaching_aer_benchmark.io import NeuralReader, behavior_at
from src.body.data.reaching_aer_benchmark.episodes import WindowBank
from src.body.models.reaching_aer_benchmark import current_model
from src.body.evaluation.reaching_aer_benchmark.metrics import metrics,save_predictions
from .runtime import seed_all, fit_current


def fit_session(root:Path,row:dict,seed:int):
    lock=root/'locks/CORE_FINAL_MODEL_LOCK.json'
    certificate=verify_seal(lock,'final_model')
    verify_seal(root/'locks/DIAGNOSTIC_TRAINING_LOCK.json','training')
    if not certificate.get('both_cross_directions_locked'):
        raise PermissionError('Supervised reference cannot precede bidirectional model locks')
    torch.set_num_threads(2); seed_all(seed)
    sid=row['session']; task=root/'runs/same_session'/f'{sid}_{seed}'
    task.mkdir(parents=True,exist_ok=True)
    ledger=AccessLedger(task/'access.jsonl',{sid:'post_lock_same_session_reference'},'supervised_reference',lock)
    reader=NeuralReader(Path(row['path']),TimeContract(),ledger)
    a,b=reader.start,reader.stop
    cuts=[a,a+.6*(b-a),a+.8*(b-a),b]
    # Align boundaries to the original grid, preserving physical separation.
    cuts=[a+np.floor((v-a)/.02)*.02 for v in cuts]
    times=[reader.contract.query_endpoints(a,cuts[i+1],(cuts[i]-a),20) for i in range(3)]
    banks=[WindowBank(reader,t,allowed=(cuts[i],cuts[i+1]),purpose='post_lock_same_session_neural')
           for i,t in enumerate(times)]
    # Labels for the final 20% remain in the independent scorer.
    y=[torch.from_numpy(behavior_at(reader.path,times[i],reader.contract,ledger,
           allowed=(cuts[i],cuts[i+1]),purpose='post_lock_same_session_training')[0]).float() for i in range(2)]
    nm,ns=banks[0].counts.mean(0),banks[0].counts.std(0,unbiased=False).clamp_min(1e-8)
    ym,ys=y[0].mean(0),y[0].std(0,unbiased=False).clamp_min(1e-8)
    stats={k:v.tolist() for k,v in zip(('neural_mean','neural_std','velocity_mean','velocity_std'),(nm,ns,ym,ys))}
    write_json(task/'normalization.json',stats)
    base=current_model()
    def pred(model,x):
        return model.velocity_decoder(model.encoder((x-nm)/ns)[:,-1])
    def batch(model,step):
        rng=np.random.default_rng(int(identity([sid,seed,step])[:8],16))
        first=int(rng.integers(max(1,len(times[0])-192+1)))
        ix=np.arange(first,min(first+192,len(times[0])))
        return pred(model,banks[0].batch(ix)),(y[0][ix]-ym)/ys,ym.new_zeros(())
    def validation(model):
        ix=np.arange(0,len(times[1]),5)
        values=[(pred(model,banks[1].batch(part))*ys+ym).numpy()
                for part in np.array_split(ix,max(1,int(np.ceil(len(ix)/384))))]
        return metrics(y[1][ix].numpy(),np.concatenate(values))['r2_mean']
    record=fit_current(base,torch.optim.AdamW(base.parameters(),lr=.001,weight_decay=.0001),
        directory=task/'gru',contract=dict(objective='current_only',stage='post_lock_same_session',
        session=sid,seed=seed,intervals=cuts,normalization=stats,core_model_lock_sha256=digest(lock)),
        steps=2000,train_batch=batch,validation=validation,allow_cpu=True)
    def ridge_features(bank):
        return torch.cat([((bank.batch(slice(k,k+384))-nm)/ns).mean(1)
                          for k in range(0,len(bank),384)]).numpy()
    ridge=Ridge(alpha=1.)
    ridge.fit(ridge_features(banks[0]),((y[0]-ym)/ys).numpy())
    joblib.dump(ridge,task/'ridge.joblib')
    with torch.no_grad():
        gru=np.concatenate([(pred(base,banks[2].batch(slice(k,k+384)))*ys+ym).numpy()
                            for k in range(0,len(times[2]),384)])
    ridge_pred=ridge.predict(ridge_features(banks[2]))*ys.numpy()+ym.numpy()
    files=[]
    for method,values in [('gru',gru),('ridge',ridge_pred)]:
        path=root/'predictions/same_session'/f'{sid}_{seed}_{method}.npz'
        meta=dict(session=sid,date=row['date'],animal='loco',seed=seed,method=method,
            category='same_session_supervised_reference',query_identity=identity(times[2].tolist()),
            label_intervals=[cuts[:2],cuts[1:3]],query_interval=cuts[2:],
            labeled_seconds=cuts[2]-cuts[0],core_model_lock_sha256=digest(lock),units='mm/s',
            ridge_features='96 channel finite-history means' if method=='ridge' else None)
        if not path.exists():
            save_predictions(path,values,times[2],reader.contract.neural_support(times[2]),contract=meta)
        files.append(str(path))
    write_json(task/'complete.json',dict(status='completed',files=files,gru_seconds=record['elapsed_s'],
                                       labeled_budget_seconds=cuts[2]-cuts[0]))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    rows=[r for r in json.loads((args.root/'manifests/data_qc.json').read_text()) if r['animal']=='loco' and r['eligible']]
    for row in rows:
        for seed in (0,1,2):
            fit_session(args.root,row,seed)


if __name__=='__main__':
    main()
