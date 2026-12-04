"""Server CPU analysis of immutable GPU arrays, with session-level result tables."""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from src.body.data.reaching_phasec import digest,read_json,write_json,write_csv
from src.body.data.reaching_phasec3 import configuration,panel
from src.body.evaluation.reaching_phasec3_diagnostics import diagnose_current,behavior_rows
from src.body.evaluation.reaching_phasec3_flow_diagnostics import diagnose_flow
from src.body.evaluation.reaching_phasec3_extract import atomic_npz
from src.body.evaluation.reaching_phasec3_statistics import primary_interactions
from src.body.trainers.reaching_phasec3 import fit_path,now


def canonical_bundles(config: dict,root: Path) -> None:
    script=Path('/home/liudemao/work project/third_party/latent_validation/validate_latent_bundle.py')
    spec=importlib.util.spec_from_file_location('c3_latent_contract_validator',script)
    validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
    summaries=[]
    for encoder in ('GRU','TCN'):
        for seed in (0,1,2):
            values=[];metadata=[]
            for session in panel(config):
                directory=fit_path(root,session,encoder,'C',seed,400)/'diagnostics'
                with np.load(directory/'canonical_latent_blocks.npz',allow_pickle=False) as stored:
                    values.append(stored['Z'])
                    assert np.all(stored['raw_support_first'][1:]>stored['raw_support_last'][:-1])
                metadata+=pd.read_csv(directory/'canonical_metadata.csv').to_dict('records')
            destination=root/'canonical'/f'{encoder}_C_seed{seed}'
            atomic_npz(destination.with_suffix('.npz'),Z=np.concatenate(values))
            write_csv(destination.with_suffix('.csv'),metadata)
            result=validator.validate(SimpleNamespace(latents=destination.with_suffix('.npz'),
                metadata=destination.with_suffix('.csv'),key='Z',min_groups=12,min_trials_per_cell=2,strict=True))
            assert result['ok'],result
            result.update(encoder=encoder,seed=seed,coordinates_shared_across_sessions=False,
                independent_animal_count=1,concatenation_for_schema_validation_only=True)
            summaries.append(result)
    write_json(root/'CANONICAL_BUNDLE_VERIFICATION.json',dict(status='passed',at=now(),results=summaries,
        validator_sha256=digest(script),population_inference=False))


def aggregate(config: dict,root: Path,family: str,history_ms: int=400) -> None:
    seeds=(0,1,2) if history_ms==400 else (0,)
    tables={name:[] for name in (('latent_autocorrelation','latent_increment_psd','latent_linear_predictability',
        'latent_history_sufficiency') if family=='C' else ('explicitF_transition_diagnostics',
        'transition_residual_structure','explicitF_increment_psd') if family=='F' else ())}
    performance=[];contracts=[];hashes={}
    for session in panel(config):
        for encoder in ('GRU','TCN'):
            for seed in seeds:
                source=fit_path(root,session,encoder,family,seed,history_ms)
                extracted=read_json(source/'extracted'/'EXTRACTION_COMPLETE.json')
                for path,expected in extracted['artifact_hashes'].items():
                    assert digest(Path(path))==expected
                if family=='C':
                    report=diagnose_current(config,session,encoder,seed,history_ms);hashes.update(report['artifact_hashes'])
                elif family=='F':
                    report=diagnose_flow(config,session,encoder,seed,history_ms);hashes.update(report['artifact_hashes'])
                for name in tables:
                    tables[name]+=pd.read_csv(source/'diagnostics'/f'{name}.csv').to_dict('records')
                description=dict(session_id=session,encoder=encoder,family=family,seed=seed,history_ms=history_ms)
                performance+=behavior_rows(source/'extracted',description)
                contract=read_json(source/'contract.json');contracts.append(dict(description,
                    encoder_parameters=contract['encoder_parameters'],total_source_parameters=contract['parameters'],
                    current_decoder_parameters=contract['current_decoder_parameters'],
                    future_head_parameters=contract['future_parameters'] if family=='D' else 0,
                    F_parameters=contract['future_parameters'] if family=='F' else 0))
    destination=root if history_ms==400 else root/'history_sensitivity'/f'history{history_ms}'
    for name,rows in tables.items():
        write_csv(destination/f'{name}.csv',rows)
    write_csv(destination/f'source_{family}_test_performance.csv',performance)
    write_csv(destination/f'source_{family}_parameter_counts.csv',contracts)
    for path in destination.glob(f'source_{family}_*.csv'):
        hashes[str(path)]=digest(path)
    for name in tables:
        path=destination/f'{name}.csv';hashes[str(path)]=digest(path)
    write_json(destination/f'SOURCE_{family}_ANALYSIS_COMPLETE.json',dict(status='completed',at=now(),
        fits=len(contracts),history_ms=history_ms,artifact_hashes=hashes))


def final_main_tables(config: dict,root: Path) -> None:
    frames=[pd.read_csv(root/f'source_{family}_test_performance.csv') for family in ('C','D','F')]
    raw=pd.concat(frames,ignore_index=True)
    raw.to_csv(root/'encoder_source_performance.csv',index=False)
    pd.concat([pd.read_csv(root/f'source_{family}_parameter_counts.csv') for family in ('C','D','F')],
        ignore_index=True).to_csv(root/'source_parameter_counts.csv',index=False)
    f=raw[raw.family.eq('F')&raw.horizon_ms.gt(0)]
    keys=['session_id','seed','encoder','history_ms','horizon_ms','split']
    pivot=f.pivot(index=keys,columns='path',values='mean_r2').reset_index()
    pivot['pure_F_gain_r2']=pivot.learned-pivot.identity
    pivot['teacher_minus_F_r2']=pivot.teacher-pivot.learned
    pivot['teacher_minus_identity_r2']=pivot.teacher-pivot.identity
    pivot.to_csv(root/'explicitF_pure_gain.csv',index=False)
    pivot.to_csv(root/'teacher_latent_ceiling.csv',index=False)
    direct=raw[raw.family.eq('D')&raw.horizon_ms.gt(0)][keys+['mean_r2']].rename(columns={'mean_r2':'direct'})
    comparison=pivot.merge(direct,on=keys,validate='one_to_one')
    comparison['explicit_F_advantage_r2']=comparison.learned-comparison.direct
    comparison.to_csv(root/'explicitF_vs_direct_future.csv',index=False)
    subset=read_json(root/'PERFORMANCE_MATCHED_SUBSET_LOCK.json')
    write_json(root/'encoder_F_interaction_statistics.json',primary_interactions(raw,panel(config),subset))


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=('C','D','F'),required=True)
    parser.add_argument('--history-ms',type=int,choices=(64,128,256,400),default=400)
    args=parser.parse_args();config,root=configuration()
    if args.history_ms==400:
        assert read_json(root/f'SOURCE_{args.family}_EXTRACTION_COMPLETE.json')['status']=='completed'
    aggregate(config,root,args.family,args.history_ms)
    if args.family=='C' and args.history_ms==400:
        canonical_bundles(config,root)
    if args.family=='F' and args.history_ms==400:
        final_main_tables(config,root)


if __name__=='__main__':
    main()
