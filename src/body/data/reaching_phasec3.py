"""Isolated C.3 session contracts with matched causal supports."""
from __future__ import annotations
import copy
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from src.body.data.odoherty_reaching import (AlignedSplit, NormalizationStats, prepare_splits,
    fit_normalization, align_and_normalize, load_config)
from src.body.data.reaching_phasec import digest, read_json, write_json


def configuration() -> tuple[dict, Path]:
    config,_ = load_config('configs/reaching/phaseC3_encoder_F_audit.yaml')
    return config,Path(config['outputs']['phaseC3_root']).resolve()


def panel(config: dict) -> list[str]:
    path = Path(config['phaseC3']['panel'])
    table = pd.read_csv(path)
    assert len(table)==12 and table.session_id.nunique()==12
    assert not table.selection_used_performance.any()
    return table.session_id.tolist()


@dataclass
class PanelData:
    session: str
    aligned: dict[str, AlignedSplit]
    stats: NormalizationStats
    contract: dict


def load_panel_data(config: dict, session: str) -> PanelData:
    assert session in panel(config)
    root = Path(config['outputs']['phaseC3_root']).resolve()
    registry = read_json(Path(config['phaseC3']['registry']))['channel_names']
    assert len(registry)==96 and len(set(registry))==96
    local = copy.deepcopy(config)
    local['data'].update(neural_region='M1',channel_registry=registry,
                         cache_root=str(root/'raw_cache'))
    raw,metadata = prepare_splits(local,session_override=session,use_cache=True)
    assert metadata['channel_names']==registry
    stats = fit_normalization(raw['train'])
    aligned,_ = align_and_normalize(raw,lag_ms=config['phaseC3']['source_lag_ms'],stride_ms=4.,stats=stats)
    contract = dict(session=session,entity='Indy',panel_sha256=digest(Path(config['phaseC3']['panel'])),
        preprocessing_fingerprint=metadata['fingerprint'],normalization=stats.to_json(),
        normalization_fit_split='train',behavior_lag_ms=50.,channel_registry=registry,
        split_support={name:dict(length=len(value.spikes),
            neural_first=float(value.neural_times_s[0]),neural_last=float(value.neural_times_s[-1]),
            behavior_first=float(value.behavior_times_s[0]),behavior_last=float(value.behavior_times_s[-1]))
            for name,value in aligned.items()})
    destination = root/'session_contracts'/f'{session}.json'
    if destination.exists():
        assert read_json(destination)==contract, f'Changed C.3 session contract: {session}'
    else:
        write_json(destination,contract)
    return PanelData(session,aligned,stats,contract)


def origins(config: dict, split: AlignedSplit, *, step: int) -> np.ndarray:
    spec = config['phaseC3']
    result = np.arange(spec['common_origin_first'],len(split.spikes)-spec['common_future_guard_steps'],step,dtype=np.int64)
    assert len(result)>100 and result[0]-99-7-3>=0
    assert result[-1]+128<len(split.spikes)
    return result


def prepare_panel() -> None:
    config,root = configuration()
    paths = []
    for session in panel(config):
        data = load_panel_data(config,session)
        values = {name:origins(config,split,step=4 if name!='test' else 1)
                  for name,split in data.aligned.items()}
        path = root/'session_contracts'/f'{session}_origins.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as saved:
                for name in values:
                    np.testing.assert_array_equal(saved[name],values[name])
        else:
            np.savez_compressed(path,**values)
        paths += [path,root/'session_contracts'/f'{session}.json']
        print(session,{key:len(value) for key,value in values.items()},flush=True)
    write_json(root/'PANEL_DATA_VERIFICATION.json',dict(status='passed',sessions=12,
        temporal_support_guard_verified=True,performance_metrics_computed=False,
        artifact_hashes={str(path):digest(path) for path in paths}))


if __name__ == '__main__':
    prepare_panel()
