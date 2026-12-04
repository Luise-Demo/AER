from .core import *

def run(a):
    out=a.out;mod=Path(__file__).resolve().parent
    if a.kind=='perturb':
        files=[mod/(n+'.py') for n in ('core','archive','source','behavior','perturb','gpu_queue','lock')]
        files += [a.report/'run_gpu.sh',a.report/'EXPERIMENT_PLAN.md',out/'config.json',out/'training.json',out/'environment.json',H/'models_sealed.json']
        files += [out/'refs'/(day(s)+'.npz') for s in read(out/'config.json')['perturb_sessions']]
        seal(out/'perturbation_source_lock.json',files,'source_only_perturbation')
    else:
        assert (out/'cpu_tests.txt').exists() and 'passed' in (out/'cpu_tests.txt').read_text()
        files=list(mod.glob('*.py'))+[ROOT/'tests/test_indy_distribution_drift.py',a.report/'EXPERIMENT_PLAN.md',out/'environment.json',out/'training.json',
              out/'config.json',out/'window_registry.csv',out/'risk_source_dates.csv',out/'perturbation_source_lock.json',out/'cpu_tests.txt']
        files+=list((out/'refs').glob('*.npz'))+[out/'days'/d/'closed.json' for d in dates(sessions('validation'))]
        files+=[ROOT/s for s in read(H/'implementation_lock.json')['files'] if s.startswith('src/') and s.endswith('.py')]
        seal(out/'protocol_lock.json',files,'locked_before_14_holdout_dates')
    print('locked',a.kind,flush=True)
if __name__=='__main__':
    a=args(__doc__,lambda p:p.add_argument('kind',choices=['perturb','holdout']));run(a)
