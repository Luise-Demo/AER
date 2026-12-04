"""Separate pretraining, source selection and prediction seals."""
from importlib.metadata import version
import platform
import sys
import pandas as pd
import torch
from .predict import part_files
from .spec import *

def lock_implementation(a):
    out=a.out
    assert read(out/'pilot/passed.json')['status']=='passed'
    env=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),node=platform.node(),torch_cuda=torch.version.cuda,
             cudnn=torch.backends.cudnn.version(),packages={p:version(p) for p in ('torch','numpy','scipy','pandas','h5py','matplotlib')})
    from importlib.metadata import distributions
    env['test_tools']={d.metadata['Name']:d.version for d in distributions(path=[str(ROOT/'third_party/python_test_tools')])}
    confirmed(out/'environment.json',env)
    local=list(Path(__file__).parent.glob('*.py'))
    dependencies=[ROOT/f for f in ('run.sh','src/scripts/indy_aer_diagnosis.py','src/body/models/dandi_aer.py',
        'src/body/models/reaching_context_adaptation.py','src/body/models/reaching_aer_benchmark.py','src/body/models/reaching_phasec2_aer.py',
        'src/body/models/reaching_phasec2_aer_extended.py','src/body/data/odoherty_reaching.py','src/body/evaluation/reaching_aer_benchmark/metrics.py',
        'src/body/data/reaching_aer_benchmark/io.py','src/body/data/reaching_aer_benchmark/contracts.py','src/body/trainers/reaching_aer_benchmark/runtime.py',
        'src/scripts/wait_phasec_gpu.py','src/scripts/wait_reaching_phasec3_gpus.py')]
    dependencies+=list((ROOT/'src/scripts/indy_context_calibration').glob('*.py'))
    dependencies+=[p for p in (ROOT/'src/body/models').glob('*.py') if p.name.startswith(('reaching','latent','temporal'))]
    for module in tuple(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if file and Path(file).resolve().is_relative_to(ROOT/'src') and Path(file).suffix=='.py':
            dependencies.append(Path(file).resolve())
    dependencies.extend([ROOT/'tests/test_indy_code_teacher.py',ROOT/'tests/test_indy_context_calibration.py',ROOT/'requirements.txt'])
    for name,h in read(out/'inputs.json')['raw'].items():assert digest(ROOT/name)==h
    files=local+dependencies+list((out/'grids').rglob('*.npz'))+list((out/'plans').rglob('*.npz'))+[
        a.report/'EXPERIMENT_PLAN.md',a.report/'run_queue.sh',a.report/'REPRODUCE.md',out/'inputs.json',out/'environment.json',out/'pilot/passed.json',out/'pilot/tests.txt',out/'roles.csv',out/'registry.json',
        out/'donors.json',out/'donors.csv',out/'permission_pools.csv',O/'manifests/data_qc.json']
    seal(out/'implementation_lock.json',files,'implementation')
    print('implementation locked',len(set(files)),flush=True)

def all_rows(out,stage):
    for branch in BRANCHES:
        for seed in SEEDS:
            directory=out/'predictions'/stage/branch/f'seed{seed}'
            complete=read(directory/'complete.json')
            expected=members(out,'validation') if stage=='select' else members(out,'test') if stage=='test' else members(out,'train')+members(out,'validation')
            assert complete['sessions']==expected
            for s in expected:
                path,side=part_files(out,stage,branch,seed,s);record=read(side)
                assert record['file_sha256']==digest(path) and (branch,seed,s,stage)==tuple(record[k] for k in ('branch','seed','session','stage'))
                assert record['grid_sha256']==digest(out/'grids'/s/(stage+'.npz'))
                for row in record['rows']:
                    yield dict(branch=branch,seed=seed,session=s,date=day(s),role=record['role'],stage=stage,
                               file=rel(path),grid_sha256=record['grid_sha256'],n=record['n'],**row)

def select(a):
    out=a.out;verify(out/'implementation_lock.json')
    rows=list(all_rows(out,'select'));df=pd.DataFrame(rows)
    assert len(df)==2*3*4*len(NATIVE) and df.r2_mean.notna().all()
    table(out/'validation_scores.csv',rows)
    summary=df.groupby(['branch','model','date']).r2_mean.mean().groupby(['branch','model']).mean()
    choices={}
    for b in BRANCHES:
        choices[b]={}
        for family,candidates in CHOICES.items():
            choices[b][family]=min(candidates,key=lambda c:(-summary[b,c],candidates.index(c)))
    confirmed(out/'selection.json',dict(selected=choices,order=CHOICES,score={b:{c:float(summary[b,c]) for c in NATIVE} for b in BRANCHES},
        interval='select [180,240)',weight='sessions and seeds within date, then equal dates',seeds=SEEDS))
    files=[out/'implementation_lock.json',out/'selection.json',out/'validation_scores.csv']
    modelsdir=out/'models'
    assert len(list(modelsdir.rglob('selected.json')))==138 and len(list(modelsdir.rglob('complete.json')))==336
    files+=list(modelsdir.rglob('step*.pt'))+list(modelsdir.rglob('*.json'))+list(modelsdir.rglob('updates/*.npz'))+list(modelsdir.rglob('attempts.jsonl'))+list(modelsdir.rglob('soft_targets/*.npz'))
    files+=list((out/'predictions/select').rglob('*.npz'))+list((out/'predictions/select').rglob('*.json'))
    seal(out/'models_sealed.json',files,'models_and_selection')
    print('selection sealed',choices,flush=True)

def seal_predictions(a):
    out=a.out;verify(out/'models_sealed.json')
    rows=list(all_rows(out,'test'))
    keys={(r['branch'],r['seed'],r['session'],r['model'],r['condition']) for r in rows}
    expected={(b,z,s,c,k) for b in BRANCHES for z in SEEDS for s in members(out,'test') for c,k in expected_keys()}
    assert keys==expected and len(rows)==3108
    table(out/'prediction_manifest.csv',rows)
    files=list((out/'predictions/test').rglob('*.npz'))+list((out/'predictions/test').rglob('*.json'))
    seal(out/'predictions_sealed.json',[out/'models_sealed.json',out/'prediction_manifest.csv',*files],'final_neural_predictions')
    print('logical test records sealed:',len(rows),flush=True)

if __name__=='__main__':
    a=args(__doc__,lambda p:p.add_argument('stage',choices=('implementation','select','predictions')))
    {'implementation':lock_implementation,'select':select,'predictions':seal_predictions}[a.stage](a)
