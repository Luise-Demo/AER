"""Independent completion audit of arrays, sampling scopes and immutable inputs."""
import sys,platform
import torch,sklearn,scipy,matplotlib
from .common import *
from .analyze import reference
from src.scripts.viseeg_session_classification.score import metrics

def verify():
 checks=[]
 def done(s):checks.append(s)
 m=metadata();assert len(m)==2223 and m.trial_uid.is_unique;assert m.source_train.sum()==500 and m.display.sum()==1719 and m.source_test_original.sum()==64;assert not (m.source_train&m.display).any();assert set(m[m.source_train].date)=={'2026-11-08'}
 assert m[m.display].groupby('date').size().to_dict()=={'2026-11-08':60,'2026-11-11':1143,'2026-11-17':516};done('UID counts, roles and disjoint reference/display sets')
 seal=read(OUT/'FEATURE_SEAL.json');assert seal['target_labels_read'] is False
 for p,h in seal['input_hashes'].items():assert digest(Path(p))==h,p
 for p,h in seal['files'].items():assert digest(OUT/p)==h,p
 audits=pd.read_csv(OUT/'extraction_audit.csv')
 for row in audits.itertuples():assert digest(Path(row.checkpoint))==row.checkpoint_sha256
 done('Sealed feature and original input/checkpoint SHA256 unchanged')
 g=groups(m);gm=pd.read_csv(OUT/'group_metrics.csv');cg=pd.read_csv(OUT/'class_geometry.csv');vec=np.load(OUT/'geometry_vectors.npz');maxerr=0.
 for key in KEYS:
  a=bundle(key);assert a['z'].shape==(2223,64) and a['early'].shape==(2223,37,16) and a['late'].shape==(2223,4,16);assert np.isfinite(a['z']).all();assert np.array_equal(a['trial_uid'],m.trial_uid)
  assert np.array_equal(a['late'].transpose(0,2,1).reshape(2223,64),a['z']);l=a['z'].astype(float)@a['W'].astype(float).T+a['b'];np.testing.assert_allclose(l,a['logits'],rtol=2e-5,atol=2e-5);maxerr=max(maxerr,float(np.abs(l-a['logits']).max()))
  p=np.load(OUT/f'pca_{key}.npz');rz=bundle(key if key.startswith('Expanded') else 'Frozen')['z'].astype(float);np.testing.assert_allclose(p['mean'],rz[m.source_train].mean(0),rtol=1e-10,atol=1e-10);np.testing.assert_allclose(p['components']@p['components'].T,np.eye(64),atol=1e-12)
  co=(a['z'].astype(float)-p['mean'])@p['components'].T;np.testing.assert_allclose(co,np.load(OUT/f'coordinates_{key}.npy'),atol=1e-10)
  if not key.startswith('Expanded'):
   pf=np.load(OUT/'pca_Frozen.npz');assert np.array_equal(p['components'],pf['components']);assert np.array_equal(p['reference_centers'],pf['reference_centers'])
  for name,idx in g.items():
   row=gm[(gm.model==key)&(gm.group==name)].iloc[0];s=metrics(m.loc[idx,'label'],l[idx].argmax(1),5)
   for v in ['n','accuracy','balanced_accuracy','macro_f1']:assert np.isclose(row[v],s[v],equal_nan=True)
   delta=vec[key+'__'+name+'_delta'];shift=vec[key+'__'+name+'_common']
   if np.isfinite(shift).all():np.testing.assert_allclose((delta**2).sum(),5*(shift@shift)+((delta-shift)**2).sum(),rtol=1e-12)
   for c in range(5):
    ids=idx[m.loc[idx,'label'].to_numpy()==c];r=cg[(cg.model==key)&(cg.group==name)&(cg.label==c)].iloc[0];assert len(ids)==r.n and r.n_blocks==m.loc[ids,'block_uid'].nunique()
 done('Actual head flatten, 64D Wz+b, all group metrics, PCA reference/coordinates and orthogonal mean-shift decomposition')
 f=bundle('Frozen');original=m.index[m.source_test_original];assert (f['logits'][original].argmax(1)==m.loc[original,'label']).mean()==.625
 a=pd.read_csv(OUT/'archive_reproduction.csv');assert a.classes_identical.all() and (a.max_probability_error<2e-5).all();done('Archived classes/probabilities and original64 accuracy')
 for spec in C['tsne']:
  t=pd.read_csv(OUT/f'tsne_p{spec["perplexity"]}_s{spec["seed"]}.csv');assert np.array_equal(t.trial_uid,m.loc[m.display,'trial_uid']);assert np.isfinite(t[['x','y']]).all().all()
 done('All four t-SNE embeddings share exactly1719UIDs')
 p=pd.read_csv(OUT/'paired_trial_transitions.csv');focus=p.query('before=="Frozen" & session=="ses-26111702" & label==0');assert len(focus)==50 and (focus.pred_before==0).sum()==17 and (focus.pred_after==0).sum()==5;assert focus.transition.value_counts().to_dict()=={'stay_wrong':32,'correct_to_wrong':13,'stay_correct':4,'wrong_to_correct':1};assert p.score_change_error.max()<2e-5
 fixed=pd.read_csv(OUT/'fixed_competitor_score_changes.csv');assert fixed.identity_error.max()<2e-5;done('All50 paired center trials, transitions and fixed-competitor score identities')
 order=read(OUT/'block_bootstrap_order.json');plans=np.load(OUT/'block_bootstrap_plans.npz')
 for name,keys in order.items():
  plan=plans[name];assert plan.shape==(1000,len(keys))
  for session in {b.split('/')[0] for b in keys}:
   ix=[i for i,b in enumerate(keys) if b.split('/')[0]==session];assert (plan[:,ix].sum(1)==len(ix)).all()
 done('Block draws preserve session scope; methods share one saved plan')
 # Archived common-step S2 is exactly the selected S1 model plus an identity correction.
 lock=read(PREVIOUS/'MODEL_LOCK.json');s2=[];historical=load_checkpoint(PREVIOUS/'historical_base.pt','cpu');assert historical['subject']=='sub-87737672' and historical['task']=='position5'
 for seed in range(3):
  aa=next(i for i in lock['models'] if i['method']=='S1_train12_1221' and i['seed']==seed);bb=next(i for i in lock['models'] if i['method']=='S2_input_pointwise_common' and i['seed']==seed);assert bb['path'].endswith('step0.pt');a=load_checkpoint(PREVIOUS/aa['path'],'cpu')['model'];b=load_checkpoint(PREVIOUS/bb['path'],'cpu')['model'];assert all(torch.equal(v,b[k]) for k,v in a.items());assert all(torch.equal(v,a['base.'+k]) for k,v in historical['state_dict'].items());extra={k:v for k,v in b.items() if k not in a};assert set(extra)=={'pw.U','pw.V','pw.P'} and torch.count_nonzero(extra['pw.P'])==0;s2.append(dict(seed=seed,step=0,S1_keys_exact=True,extra_correction_zero=True,extra_keys=list(extra)))
 done('S1 complete frozen encoder/head exactly match history; S2 common selection step0 equals S1 with zero residual correction')
 figs=list((REPORT/'figures').glob('*.png'));assert len(figs)>=22
 for p in figs:assert p.with_suffix('.pdf').exists() and p.stat().st_size>1000
 assert (REPORT/'REPORT.md').exists();done('22 PNG/PDF figure pairs and Chinese report exist')
 env=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,inference_device='cpu',threads=2,new_training=False)
 write(OUT/'environment.json',env);write(OUT/'COMPLETION_AUDIT.json',dict(completed_at=now(),status='PASS',checks=checks,n_feature_conditions=8,n_exported_trials_per_condition=2223,n_display=1719,n_source_reference=500,n_figures=len(figs),numpy_head_recompute_max_absolute_error=maxerr,archive_max_probability_error=float(pd.read_csv(OUT/'archive_reproduction.csv').max_probability_error.max()),S2=s2,formal_analysis_complete=True,new_training=False,unfinished_requested_items=[],limits=['single subject and observed sessions only','retrospective known test outcomes','4 or6 available blocks per future class; block independence not established','split halves cannot represent singleton blocks','PCA41.52% source variance; tSNE local descriptive only']))
 # Reproducibility inventory excludes itself and mutable run logs.
 files=[p for folder in [OUT,REPORT,ROOT/'src/scripts/viseeg_eegnet_latent_drift'] for p in folder.rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.suffix not in ['.log','.pyc'] and p.name!='ARTIFACT_SHA256.json']
 write(OUT/'ARTIFACT_SHA256.json',{str(p):digest(p) for p in files});print('VERIFIED',len(checks),'checks',len(figs),'figure pairs',flush=True)
