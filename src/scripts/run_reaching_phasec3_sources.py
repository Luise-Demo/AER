"""Verified stage-wise GPU launch for the C.3 factorial sources."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import unittest
import torch
from src.body.data.reaching_phasec import read_json,write_json,write_csv,digest
from src.body.data.reaching_phasec3 import configuration,panel,load_panel_data
from src.body.models.reaching_phasec3 import initial_source,StatelessCausalTCN
from src.body.trainers.reaching_phasec3 import train_source,now,fit_path


def verify_manifest(path: Path) -> dict:
    proof=read_json(path)
    assert proof['status']=='passed'
    for name,expected in proof.get('artifact_hashes',{}).items():
        assert digest(Path(name))==expected,f'Changed audit prerequisite:{name}'
    return proof


def prepare(stage: str,queue: str) -> None:
    config,root=configuration()
    verify_manifest(root/'SEMANTICS_CPU_VERIFICATION.json')
    verify_manifest(root/'PANEL_DATA_VERIFICATION.json')
    assert read_json(root/'gru_hidden_state_numerical_audit.json')['status']=='passed'
    suites=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('tests.test_reaching_phasec3_models','tests.test_reaching_phasec3_statistics','tests.test_reaching_phasec3_training'))
    result=unittest.TextTestRunner(verbosity=2).run(suites)
    if not result.wasSuccessful():
        raise RuntimeError('Source contract tests failed')
    base=sum(p.numel() for p in initial_source('GRU','C',0).encoder.parameters())
    rows=[dict(encoder='GRU',width=64,encoder_parameters=base,relative_to_GRU=1.,eligible=True,selected=True)]
    for width in config['phaseC3']['tcn_widths']:
        count=sum(p.numel() for p in StatelessCausalTCN(width).parameters())
        eligible=abs(count/base-1)<=config['phaseC3']['tcn_parameter_tolerance']
        rows.append(dict(encoder='TCN',width=width,encoder_parameters=count,relative_to_GRU=count/base,
            eligible=eligible,selected=eligible and width==64))
    assert [r['width'] for r in rows if r['encoder']=='TCN' and r['eligible']]==[64]
    for name in ('encoder_parameter_match.csv','GRU_TCN_PARAMETER_MATCH.csv'):
        path=root/name
        if not path.exists():
            write_csv(path,rows)
    paths=[Path(__file__),Path('src/body/trainers/reaching_phasec3.py'),Path('src/body/models/reaching_phasec3.py'),
        Path('src/body/data/reaching_phasec3.py'),Path('configs/reaching/phaseC3_encoder_F_audit.yaml'),
        root/'SEMANTICS_CPU_VERIFICATION.json',root/'PANEL_DATA_VERIFICATION.json',
        root/'gru_hidden_state_numerical_audit.json',root/'encoder_parameter_match.csv',
        root/'LATENT_DIAGNOSTIC_PROTOCOL.md']
    hashes={str(p.resolve()):digest(p) for p in paths}
    proof=dict(status='passed',at=now(),tests_run=result.testsRun,artifact_hashes=hashes,
        stage=stage,parameter_selection='width64 only eligible; no test/validation width search',
        formal_neural_inference=False)
    path=root/'queues'/queue;write_json(path/'CPU_VERIFICATION.json',proof)
    hashes[str((path/'CPU_VERIFICATION.json').resolve())]=digest(path/'CPU_VERIFICATION.json')
    write_json(path/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,
        cwd=str(Path.cwd()),command=[sys.executable,'-u','-m','src.scripts.run_reaching_phasec3_sources',
            '--run','--stage',stage,'--queue',queue]))


def run(stage: str,queue: str) -> None:
    config,root=configuration();verify_manifest(root/'queues'/queue/'CPU_VERIFICATION.json')
    if not torch.cuda.is_available():
        raise RuntimeError('C.3 formal training requires an idle reserved GPU')
    if stage!='C':
        lock=read_json(root/'CURRENT_LATENT_REVIEW_LOCK.json')
        assert lock['status']=='reviewed_and_locked'
    if stage=='F':
        assert read_json(root/'SOURCE_D_TRAINING_COMPLETE.json')['status']=='completed'
    reports=[]
    for session in panel(config):
        data=load_panel_data(config,session)
        for seed in config['phaseC3']['seeds']:
            for encoder in config['phaseC3']['encoders']:
                report=train_source(config,data,encoder,stage,seed)
                reports.append(report)
                write_json(root/f'SOURCE_{stage}_TRAINING_PROGRESS.json',dict(at=now(),completed=len(reports),
                    total=72,last=dict(session_id=session,encoder=encoder,seed=seed),test_performance_read=False))
        del data
    assert len(reports)==72
    rows=[];hashes={}
    for item in reports:
        rows.append(dict(session_id=item['session_id'],encoder=item['encoder'],family=stage,seed=item['seed'],
            history_ms=400,path={'C':'current','D':'direct','F':'learned'}[stage],horizon_ms=0,split='validation',
            **item['validation_current']))
        path=fit_path(root,item['session_id'],item['encoder'],stage,item['seed'],400)/'FIT_COMPLETE.json'
        hashes[str(path)]=digest(path)
    write_csv(root/f'source_{stage}_validation_current.csv',rows)
    write_json(root/f'SOURCE_{stage}_TRAINING_COMPLETE.json',dict(status='completed',at=now(),fits=72,
        family=stage,artifact_hashes=hashes,test_performance_read=False))


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true')
    parser.add_argument('--stage',choices=('C','D','F'),required=True);parser.add_argument('--queue',required=True)
    args=parser.parse_args()
    if args.prepare==args.run:
        parser.error('Choose exactly one of prepare/run')
    prepare(args.stage,args.queue) if args.prepare else run(args.stage,args.queue)


if __name__=='__main__':
    main()
