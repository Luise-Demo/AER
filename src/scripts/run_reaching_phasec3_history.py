"""Prespecified seed0 history retraining after the complete main factorial."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import unittest
from src.body.data.reaching_phasec import digest,read_json,write_json
from src.body.data.reaching_phasec3 import configuration,panel,load_panel_data
from src.body.trainers.reaching_phasec3 import train_source,now
from src.body.evaluation.reaching_phasec3_extract import extract_source
from src.scripts.run_reaching_phasec3_sources import verify_manifest


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true');parser.add_argument('--queue',required=True)
    args=parser.parse_args()
    if args.prepare==args.run:
        parser.error('Choose exactly one action')
    config,root=configuration();queue=root/'queues'/args.queue
    if args.prepare:
        suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in (
            'tests.test_reaching_phasec3_models','tests.test_reaching_phasec3_training','tests.test_reaching_phasec3_diagnostics'))
        result=unittest.TextTestRunner(verbosity=2).run(suite);assert result.wasSuccessful()
        paths=[Path(__file__),Path('src/body/models/reaching_phasec3.py'),Path('src/body/trainers/reaching_phasec3.py'),
            Path('src/body/data/reaching_phasec3.py'),Path('src/body/evaluation/reaching_phasec3_extract.py'),
            Path('configs/reaching/phaseC3_encoder_F_audit.yaml')]
        hashes={str(path.resolve()):digest(path) for path in paths}
        write_json(queue/'CPU_VERIFICATION.json',dict(status='passed',at=now(),tests_run=result.testsRun,
            artifact_hashes=hashes,all_history_lengths_share_origins=True,history400_reuses_main=True))
        hashes[str((queue/'CPU_VERIFICATION.json').resolve())]=digest(queue/'CPU_VERIFICATION.json')
        write_json(queue/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,
            cwd=str(Path.cwd()),command=[sys.executable,'-u','-m','src.scripts.run_reaching_phasec3_history',
                '--run','--queue',args.queue]))
        return
    verify_manifest(queue/'CPU_VERIFICATION.json')
    review=read_json(root/'MAIN_FACTORIAL_REVIEW_LOCK.json')
    assert review['status']=='reviewed_and_locked'
    for path,expected in review['artifact_hashes'].items():
        assert digest(Path(path))==expected
    count=0;reports=[]
    # Finish every short-history fit before reading any of their test predictions.
    for family in ('C','D','F'):
        for session in panel(config):
            data=load_panel_data(config,session)
            for history_ms in (64,128,256):
                for encoder in ('GRU','TCN'):
                    report=train_source(config,data,encoder,family,0,history_ms)
                    reports.append(report);count+=1
                    write_json(root/'HISTORY_TRAINING_PROGRESS.json',dict(at=now(),completed=count,total=216,
                        last=dict(session_id=session,encoder=encoder,family=family,history_ms=history_ms)))
            del data
    assert count==216
    write_json(root/'HISTORY_TRAINING_COMPLETE.json',dict(status='completed',at=now(),fits=216,
        history400_reuses_main=True,test_performance_read=False,
        checkpoint_hashes=[dict(session_id=r['session_id'],encoder=r['encoder'],family=r['family'],
            history_ms=r['history_ms'],sha256=r['checkpoint_sha256']) for r in reports]))
    hashes={}
    for session in panel(config):
        data=load_panel_data(config,session)
        for history_ms in (64,128,256):
            for family in ('C','D','F'):
                for encoder in ('GRU','TCN'):
                    report=extract_source(config,data,encoder,family,0,history_ms)
                    hashes.update(report['artifact_hashes'])
        del data
    write_json(root/'HISTORY_EXTRACTION_COMPLETE.json',dict(status='completed',at=now(),fits=216,
        artifact_hashes=hashes))


if __name__=='__main__':
    main()
