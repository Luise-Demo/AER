"""Expand sealed experiment IDs and independently audit physical grids before GPU fitting."""
import collections
from pathlib import Path
import numpy as np
from src.scripts.indy_code_teacher.spec import *
from src.scripts.indy_context_calibration.data import times,positions

def run(a):
    out=a.out;lock=verify(out/'implementation_lock.json'); folder=out/'registration';folder.mkdir(exist_ok=True)
    train,val,test=(members(out,role) for role in ('train','validation','test'))
    expected=[];fits=[];exposures=[];support_counts={}
    details={'MOM':'本会话前 60 秒 Moments 校正，底座零修正','F0':'固定 gate=1 的 G5，19 个训练会话预热 1000 步'}
    for c in (*CONDITIONS,*SHARED,*STATIC,*DIRECT):
        kind,loss,n=c.split('-')
        family={'C':'冻结底座及修正基，训练当天条件生成器','S':'冻结底座及修正基，训练单一共享 11 维码','I':'冻结底座，独立训练共享码与修正基','D':'全源普通编解码器从头训练'}[kind]
        objective={'MSE':'真实速度 MSE','KD01':'真实速度 MSE 加 0.1 倍预测蒸馏','KD1':'真实速度 MSE 加 1 倍预测蒸馏'}[loss]
        details[c]=f'{family}，{objective}，第 {n} 步'
    dictionary=[]
    for b in BRANCHES:
        branch='首会话底座，2000 步' if b=='B1' else '19 会话底座，2000 步'
        for c,definition in details.items():dictionary.append(dict(branch=b,model=c,key=b+'/'+c,definition=definition,pretraining=branch))
        for k,init in [('T-F0','当天 F0 代码'),('T-Z','全零代码')]:
            dictionary.append(dict(branch=b,model=k,key=b+'/'+k,definition='从'+init+'出发，冻结模型，仅拟合 11 个系数；200 步',pretraining=branch))
        for z in SEEDS:
            for s in test:
                for c,k in expected_keys():expected.append(dict(branch=b,seed=z,session=s,model=c,condition=k))
            for c,marks in [('BASE',[2000]),('F0',[1000]),('C-MSE',[1000,8600]),('C-KD01',[1000]),('C-KD1',[1000]),
                   ('S-MSE',[1000]),('S-KD01',[1000]),('S-KD1',[1000]),('I-MSE',[2000,9600]),('D-MSE',[4000,11600])]:
                fits.append(dict(branch=b,seed=z,trajectory=c,source='pooled',milestones=marks,steps=max(marks)))
            for s in train+val:
                for init in ('T-F0','T-Z'):
                    fits.append(dict(branch=b,seed=z,trajectory=init,source=s,milestones=list(range(0,201,20)),steps=200))
    for s,role in roles(out).items():
        t=times(s)
        for stage in PERMISSIONS[role]:
            with np.load(out/'grids'/s/(stage+'.npz')) as f:
                a0,b0=f['bounds_s'];ms=f['relative_ms'];end=t[0]+ms/1000
                np.testing.assert_array_equal(f['endpoints_s'],end)
                lower,upper,bs,valid=positions(t,end)
                assert valid.all() and np.all(np.diff(ms)==20)
                np.testing.assert_array_equal(np.unique(np.r_[lower.ravel(),upper.ravel()]),f['position_ids'])
                np.testing.assert_array_equal(bs,f['behavior_s']);ns=f['neural_s']
                assert np.all(ns[:,0]>=a0) and np.all(ns[:,1]<b0) and np.all(bs[:,0]>=a0) and np.all(bs[:,1]<b0)
                support_counts[role,stage]=support_counts.get((role,stage),0)+len(ms)
    for z in SEEDS:
        pdir=out/'plans'/f'seed{z}'
        for path in sorted(pdir.rglob('*.npz')):
            with np.load(path) as d:
                mat=d['endpoint_index'];dup=np.sum(np.diff(np.sort(mat,axis=1),axis=1)==0,axis=1)
                exposures.append(dict(seed=z,plan=str(path.relative_to(pdir)),batches=len(mat),query_exposures=mat.size,
                      within_batch_repeated_exposures=int(dup.sum()),batches_with_repeat=int((dup>0).sum()),
                      largest_within_batch_repeat_count=int(dup.max()),sha256=digest(path)))
    assert len(expected)==3108 and len(fits)==336 and sum(r['steps'] for r in fits)==282000
    table(folder/'expected_test.csv',expected);table(folder/'expected_fits.csv',fits);table(folder/'model_codes.csv',dictionary);table(folder/'sampling_counts.csv',exposures)
    confirmed(folder/'inventory.json',dict(implementation_sha256=lock,roles=[len(train),len(val),len(test)],planned_updates=sum(r['steps'] for r in fits),
        expected_test=len(expected),expected_fits=len(fits),raw_support_checked={r+'_'+s:n for (r,s),n in support_counts.items()},
        files={rel(p):digest(p) for p in [folder/'expected_test.csv',folder/'expected_fits.csv',folder/'model_codes.csv',folder/'sampling_counts.csv',Path(__file__).resolve()]}))
if __name__=='__main__':run(args(__doc__))
