"""C.3-owned rolling-fold access and source-normalized cross-session data."""
from __future__ import annotations
import copy
import fcntl
import datetime as dt
from src.body.utils import artifact_json as json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import (SessionData,NeuralContext,read_json,write_json,digest,
    query_origins,save_episode,stable_seed)


def cross_configuration() -> tuple[dict,Path]:
    config,_=load_config('configs/reaching/phaseC3_cross_session.yaml')
    root=Path(config['outputs']['phaseC3_root']).resolve()/'cross_session'
    return config,root


def verify_lock(path: Path,status: str) -> dict:
    contents=read_json(path)
    if contents['status']!=status or not contents.get('artifact_hashes'):
        raise PermissionError(f'Completed, explicit scientific lock required:{path}')
    for name,expected in contents['artifact_hashes'].items():
        if digest(Path(name))!=expected:
            raise PermissionError(f'Changed locked artifact:{name}')
    return contents


class CrossAccess:
    allowed={'reference':{'source'},'training':{'train'},'basis':{'source','train'},
        'checkpoint_selection':{'validation'},'validation_oracle':{'validation'},
        'final_evaluation':{'fold_test'}}

    def __init__(self,root: Path,fold: str) -> None:
        self.root,self.fold=root,fold
        table=pd.read_csv(root/'rolling_folds.csv')
        rows=table[table.fold_id.eq(fold)]
        if rows.empty:
            raise ValueError('Unknown rolling fold')
        self.roles=dict(zip(rows.session_id,rows.role))

    def sessions(self,role: str) -> list[str]:
        return [session for session,assigned in self.roles.items() if assigned==role]

    def check(self,session: str,purpose: str,*,adapter_kind: str|None=None) -> None:
        role=self.roles[session]
        if role not in self.allowed.get(purpose,set()):
            raise PermissionError(f'C.3 {self.fold}/{session}/{role} cannot be used for{purpose}')
        lock=None
        if purpose=='final_evaluation':
            if adapter_kind not in ('common','native'):
                raise PermissionError('Final evaluation must name its separately locked adapter stage')
            path=self.root/f'{adapter_kind.upper()}_CROSS_MODELS_LOCK.json'
            verify_lock(path,'locked');lock=digest(path)
        with (self.root/'session_access.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(at=dt.datetime.now(dt.timezone.utc).isoformat(),
                fold_id=self.fold,session_id=session,role=role,purpose=purpose,adapter_kind=adapter_kind,
                final_model_lock_sha256=lock))+'\n')


class CrossSession:
    def __init__(self,config: dict,session: str,source_contract: dict,root: Path) -> None:
        local=copy.deepcopy(config)
        local['outputs']['phaseC_root']=str(root)
        local['data']['cache_root']=str(root/'raw_cache')
        audit=dict(channel_registry=source_contract['channel_registry'],
            normalization=source_contract['normalization'],source_lag_ms=50.)
        lock_path=root/'raw_cache_locks'/f'{session}.lock';lock_path.parent.mkdir(parents=True,exist_ok=True)
        with lock_path.open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            self.loaded=SessionData(local,session,audit)
        self.session=session;self.raw=self.loaded.raw;self.aligned=self.loaded.aligned;self.stats=self.loaded.stats

    def context(self,seconds: int,seed: int,style: str) -> NeuralContext:
        return self.loaded.context(seconds,seed,style)

    def query(self,split: str,origins: np.ndarray,device: torch.device,
              horizons: tuple[int,...]=(0,16,32,64,96)) -> tuple[torch.Tensor,torch.Tensor]:
        positions=origins[:,None]+np.arange(-99,1)[None,:]
        x=self.raw[split].spikes[positions]
        y=self.aligned[split].velocity[origins[:,None]+np.asarray(horizons)[None,:]]
        return torch.as_tensor(x,device=device),torch.as_tensor(y,device=device)

    def episode(self,seconds: int,seed: int,style: str,split: str,step: int,path: Path,
                sample: int|None=None) -> tuple[NeuralContext,np.ndarray]:
        context=self.context(seconds,seed,style)
        origins=query_origins(len(self.aligned[split].spikes),context.intervals if split=='train' else None,step=step)
        if sample is not None:
            origins=np.sort(np.random.default_rng(seed).choice(origins,min(sample,len(origins)),replace=False))
        save_episode(path,context,origins,split,self.session)
        return context,origins


def prepare_cross_contract() -> None:
    config,root=cross_configuration();main=root.parent
    verify_lock(main/'MECHANISM_REVIEW_LOCK.json','reviewed_and_locked')
    root.mkdir(parents=True,exist_ok=True)
    if (root/'CROSS_EXECUTION_LOCK.json').exists():
        verify_lock(root/'CROSS_EXECUTION_LOCK.json','locked')
        return
    original=Path(config['phaseC3_cross']['inherited_folds'])
    destination=root/'rolling_folds.csv'
    if destination.exists():
        assert destination.read_bytes()==original.read_bytes()
    else:
        destination.write_bytes(original.read_bytes())
    table=pd.read_csv(destination)
    assert set(table.fold_id)=={'fold1','fold2','fold3'}
    for _,fold in table.groupby('fold_id'):
        for earlier,later in (('train','validation'),('validation','fold_test')):
            assert fold[fold.role.eq(earlier)].date.max()<fold[fold.role.eq(later)].date.min()
        assert len(fold[fold.role.eq('train')])>config['phaseC3_cross']['future_basis_rank']
    source=read_json(main/'session_contracts'/'indy_20160411_02.json')
    write_json(root/'SOURCE_NORMALIZATION_CONTRACT.json',source)
    reference=Path('outputs/reaching/phaseC/phaseC_reference_context.npz')
    copy_path=root/'source_reference_context.npz'
    if copy_path.exists():
        assert digest(copy_path)==digest(reference)
    else:
        copy_path.write_bytes(reference.read_bytes())
    paths=[Path(__file__),Path('configs/reaching/phaseC3_cross_session.yaml'),main/'CROSS_SESSION_PROTOCOL.md',
        main/'MECHANISM_REVIEW_LOCK.json',destination,root/'SOURCE_NORMALIZATION_CONTRACT.json',copy_path]
    write_json(root/'CROSS_EXECUTION_LOCK.json',dict(status='locked',at=dt.datetime.now(dt.timezone.utc).isoformat(),
        artifact_hashes={str(path.resolve()):digest(path) for path in paths},
        performance_read=False,previously_exposed_within_Indy_sensitivity=True,
        unique_fold_test_sessions=int(table[table.role.eq('fold_test')].session_id.nunique()),
        folds_chosen_by_dates=True,target_normalization_not_fitted_with_labels=True))


if __name__=='__main__':
    prepare_cross_contract()
