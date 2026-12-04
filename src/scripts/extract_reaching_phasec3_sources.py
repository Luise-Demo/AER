"""Seal validation-only selection before any C.3 test extraction."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import unittest
import pandas as pd
from src.body.data.reaching_phasec import digest,read_json,write_json
from src.body.data.reaching_phasec3 import configuration,panel,load_panel_data
from src.body.evaluation.reaching_phasec3_statistics import performance_subset
from src.body.evaluation.reaching_phasec3_extract import extract_source
from src.body.trainers.reaching_phasec3 import now
from src.scripts.run_reaching_phasec3_sources import verify_manifest


def seal_selection(config: dict,root: Path,family: str) -> None:
    completed=read_json(root/f'SOURCE_{family}_TRAINING_COMPLETE.json')
    assert completed['status']=='completed' and completed['fits']==72
    for name,expected in completed['artifact_hashes'].items():
        assert digest(Path(name))==expected
    if family=='C':
        path=root/'TCN_SOURCE_SELECTION_LOCK.json'
        if not path.exists():
            table=pd.read_csv(root/'source_C_validation_current.csv')
            assert set(table.split)=={'validation'} and len(table)==72
            seed0=table[table.seed.eq(0)].pivot(index='session_id',columns='encoder',values='mean_r2')
            assert set(seed0.index)==set(panel(config)) and not seed0.isna().any().any()
            delta=seed0.TCN-seed0.GRU
            write_json(path,dict(status='locked',at=now(),selected_TCN_width=64,
                selection_split='validation',only_parameter_eligible_width=True,
                mean_seed0_TCN_minus_GRU=float(delta.mean()),
                catastrophic_current_gap=bool(delta.mean() < -.10),
                architecture_search_extended=False,test_performance_read=False,
                session_deltas={key:float(value) for key,value in delta.items()},
                training_complete_sha256=digest(root/'SOURCE_C_TRAINING_COMPLETE.json'),
                validation_csv_sha256=digest(root/'source_C_validation_current.csv')))
    if family=='F':
        path=root/'PERFORMANCE_MATCHED_SUBSET_LOCK.json'
        if not path.exists():
            selection=performance_subset(pd.read_csv(root/'source_F_validation_current.csv'),panel(config))
            selection.update(at=now(),test_performance_read=False,
                validation_csv_sha256=digest(root/'source_F_validation_current.csv'))
            write_json(path,selection)


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true');parser.add_argument('--family',choices=('C','D','F'),required=True)
    parser.add_argument('--queue',required=True);args=parser.parse_args()
    if args.prepare==args.run:
        parser.error('Choose exactly one action')
    config,root=configuration();destination=root/'queues'/args.queue
    if args.prepare:
        suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_reaching_phasec3_diagnostics')
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        assert result.wasSuccessful()
        paths=[Path(__file__),Path('src/body/evaluation/reaching_phasec3_extract.py'),
            Path('src/body/evaluation/reaching_phasec3_diagnostics.py'),Path('src/body/models/reaching_phasec3.py'),
            Path('src/body/trainers/reaching_phasec3.py'),Path('src/body/data/reaching_phasec3.py'),
            Path('configs/reaching/phaseC3_encoder_F_audit.yaml')]
        hashes={str(path.resolve()):digest(path) for path in paths}
        write_json(destination/'CPU_VERIFICATION.json',dict(status='passed',at=now(),artifact_hashes=hashes,
            tests_run=result.testsRun,test_data_read=False))
        hashes[str((destination/'CPU_VERIFICATION.json').resolve())]=digest(destination/'CPU_VERIFICATION.json')
        write_json(destination/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,
            cwd=str(Path.cwd()),command=[sys.executable,'-u','-m','src.scripts.extract_reaching_phasec3_sources',
            '--run','--family',args.family,'--queue',args.queue]))
    else:
        verify_manifest(destination/'CPU_VERIFICATION.json');seal_selection(config,root,args.family)
        hashes={}
        for session in panel(config):
            data=load_panel_data(config,session)
            for seed in config['phaseC3']['seeds']:
                for encoder in config['phaseC3']['encoders']:
                    item=extract_source(config,data,encoder,args.family,seed)
                    hashes.update(item['artifact_hashes'])
            del data
        write_json(root/f'SOURCE_{args.family}_EXTRACTION_COMPLETE.json',dict(status='completed',at=now(),
            fits=72,artifact_hashes=hashes))


if __name__=='__main__':
    main()
