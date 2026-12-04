import numpy as np
import pandas as pd
import pytest
from src.scripts.indy_distribution_drift import core, days, detection, perturb, archive


def test_dates_and_two_stage_access(tmp_path):
    now='20161014'
    previous=['20161007','20161011','20161013']
    assert core.hist_days(now,previous,previous[:1])['LAST3']==previous
    for invalid in [now,'20161015']:
        with pytest.raises(PermissionError):
            core.hist_days(now,previous+[invalid],previous[:1])
    s=core.sessions('test')[0]
    d=tmp_path/'days'/now
    d.mkdir(parents=True)
    (d/'preopen.json').touch()
    with pytest.raises(PermissionError):
        core.authorize(tmp_path,s,'A')
    (tmp_path/'protocol_lock.json').touch()
    core.authorize(tmp_path,s,'A')
    with pytest.raises(PermissionError):
        core.authorize(tmp_path,s,'B')
    (d/'after_A.json').touch()
    core.authorize(tmp_path,s,'B')
    with pytest.raises(PermissionError):
        core.authorize(tmp_path,s,'T')
    with pytest.raises(PermissionError):
        archive.truth(tmp_path,s,np.arange(5),'score')


def test_same_day_pooling_before_alert():
    ref=np.array([4.,10.])
    rate,L,flag=days.daily_observation([[1.,2.],[5.,8.]],ref)
    np.testing.assert_array_equal(rate,[3.,5.])
    np.testing.assert_array_equal(flag,[False,True])
    np.testing.assert_allclose(L,core.drop(ref,rate))


def test_half_open_bins_include_once_and_tail():
    a=1234.567
    e=a+np.arange(core.N+1)*28/1000
    stream=np.array([a,np.nextafter(e[1],-np.inf),e[1],e[-1],np.nextafter(a+60,-np.inf)])
    x=core.diag_bins([stream],a)
    assert (x[0,0],x[1,0],x.sum(),len(stream)-x.sum())==(2,1,3,2)
    assert abs(a+60-e[-1]-.024)<1e-12


def test_silent_eligible_and_raw_half_rate():
    ref=np.array([20.,19.,40.])/60
    rate=np.array([0.,0.,20.])/60
    ok=core.eligible(ref)
    result=core.rate_metrics(ref,rate,ok)
    assert ok.tolist()==[True,False,True] and result['count']==2 and result['n']==2
    assert np.isfinite(core.drop(ref,rate)).all() and core.drop(ref,rate)[2]<1
    c=core.confusion([False,False],[False,False])
    assert c['tn']==2 and np.isnan(c['precision']) and np.isnan(c['recall'])


def test_pearson_and_constant_channels():
    rng=np.random.default_rng(333)
    x=rng.integers(0,5,(140,6)).astype(float);x[:,0]=1
    y=(x-np.arange(6))/(1+np.arange(6))
    a,b=core.corr(x),core.corr(y)
    assert np.isnan(a[0]).all()
    np.testing.assert_allclose(a,b,atol=1e-13,equal_nan=True)


def test_dual_support():
    ns=np.array([[0,.7],[-.1,.4],[.1,1],[.1,.7],[.1,.7]])
    bs=np.array([[0,.8],[0,.8],[0,.8],[-.1,.8],[0,1.]])
    np.testing.assert_array_equal(core.mask_B(ns,bs,0,1),[1,0,0,0,0])


def test_identity_permutation_reuses_dates_and_flags():
    L=np.arange(5*12).reshape(5,12);flags=L%3==0
    layer=np.repeat(np.arange(3),4)
    l,f,ix=detection.permute_history(L,flags,layer,np.random.default_rng(41))
    for d in range(5):
        np.testing.assert_array_equal(layer[ix[d]],layer)
        np.testing.assert_array_equal(np.sort(ix[d]),np.arange(12))
    np.testing.assert_array_equal(f,l%3==0)
    trips=np.array([[0,1,2],[1,2,3]])
    np.testing.assert_array_equal(l[trips][0,1:],l[trips][1,:2])
    np.testing.assert_array_equal(f.sum(1),flags.sum(1))
    assert np.any(ix!=np.arange(12))


def test_nested_draw_and_undisturbed_replay():
    events={w:[np.arange(150),np.arange(12)] for w in ['A','B']}
    u=perturb.uniforms(events,[0],1,3)
    for w in events:
        full,mid,low=(perturb.thin(events,u,w,p) for p in [1.,.75,.5])
        np.testing.assert_array_equal(full[0],events[w][0])
        np.testing.assert_array_equal(low[1],full[1])
        assert np.isin(low[0],mid[0]).all() and len(low[0])<len(mid[0])<len(full[0])
    y=np.arange(32).reshape(-1,2).astype(float)
    pr=-y
    assert archive.independent(y,pr)['r2_mean']<0
    assert perturb.check_replay(pr,pr.copy(),y)==(0,0)
    with pytest.raises(AssertionError):
        perturb.check_replay(pr+1,pr,y)


def test_actual_teacher_mean_and_donor_ties():
    ss=core.sessions('train');s=core.sessions('validation')[0]
    row=dict(session=s,role='validation',stage='late',model='F0',branch='B19',seed=1)
    cross=pd.DataFrame([dict(**row,condition='cross',donor=t,r2_mean=i/100) for i,t in enumerate(ss)])
    src=pd.DataFrame([dict(**row,condition='teacher_mean',r2_mean=-.7,array='real',file='scores')])
    features=dict(rate=np.ones(96))
    ref={'A':dict(elig=np.ones(96,bool),rate=np.ones(96))}
    mapping=days.donor_map(s,features,{t:features for t in ss},ref)
    assert mapping['neural']==ss[0] and mapping['recent']==min(t for t in ss if core.day(t)==core.day(ss[-1]))
    value=archive.actual_teacher_scores(src,cross,mapping,s,'B19',1)
    assert value['n_donors']==19 and value['actual_mean']==-.7 and value['mean_array']=='real'
    assert value['actual_mean']!=cross.r2_mean.mean()
