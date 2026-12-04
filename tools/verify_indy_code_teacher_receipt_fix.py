"""Document the only source-fit change, reproduce the failed receipt and seal recovery."""
import difflib
import json
from src.scripts.indy_code_teacher.spec import *

def run(a):
    out=a.out;source=ROOT/'src/scripts/indy_code_teacher';verify(out/'implementation_lock.json')
    amendment=out/'recovery';amendment.mkdir(exist_ok=True)
    old=(source/'train.py').read_text()
    new=(source/'train_receipt_fix.py').read_text()
    one="fit_labels='fit',role=roles(out)[s]))"
    assert old.count(one)==1 and old.replace(one,"fit_labels='fit'))")==new
    tested=[]
    for folder in (modelroot(out,'B1',0)/'teachers').glob('*'):
        vals=[read(f) for f in sorted(folder.glob('*/candidates/*.json'))]
        if len(vals)!=22:continue
        best=min(vals,key=lambda r:(-r['r2'],r['step'],r['init']!='T-F0'))
        try:dict(**best,role=roles(out)[folder.name])
        except TypeError as e:err=str(e)
        else:raise AssertionError('Failure not reproduced')
        payload=dict(**best,fit_labels='fit')
        assert payload['role']==roles(out)[folder.name]
        tested.append(dict(session=folder.name,existing=22,exception=err,selected_init=best['init'],selected_step=best['step'],role=payload['role']))
    assert tested
    for name,patch in [('train','train_receipt_fix'),('queue','queue_recovery')]:
        delta=''.join(difflib.unified_diff((source/(name+'.py')).read_text().splitlines(True),(source/(patch+'.py')).read_text().splitlines(True),name,patch))
        (amendment/(name+'.diff')).write_text(delta)
    confirmed(amendment/'receipt_test.json',dict(status='passed',original_implementation=digest(out/'implementation_lock.json'),case=tested,
        reason='remove duplicate role keyword already stored in selected candidate; no changes to objective, selection, endpoints or updates',
        queue='dispatch corrected source worker; immediate idle recheck after a failed controller; preserve half-hour cadence when occupied'))
    files=[source/'train_receipt_fix.py',source/'queue_recovery.py',out/'implementation_lock.json',Path(__file__).resolve(),*amendment.glob('*')]
    seal(out/'models/implementation_recovery.json',files,'technical_receipt_fix')
if __name__=='__main__':run(args(__doc__))
