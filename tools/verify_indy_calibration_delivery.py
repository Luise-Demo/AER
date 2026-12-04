"""Read-only verification of completed fits, scores and primary paired estimates."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import re

import numpy as np
import pandas as pd
from PIL import Image
from src.body.evaluation.reaching_aer_benchmark.metrics import clustered_pair, holm

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def single_contrast(frame, arms, signs, expected):
    pivot = frame.pivot(index=['session','date','seed'], columns='condition', values='r2_mean')
    assert pivot[arms].notna().all().all()
    within = sum(pivot[arm] * sign for arm, sign in zip(arms, signs))
    means = within.groupby(['session','date']).mean()
    date = means.index.get_level_values('date').to_numpy()
    measured = clustered_pair(means.to_numpy(), date, seed=20261013, repeats=10000)
    balanced = clustered_pair(means.to_numpy(), date, seed=20261013, repeats=10000, weighting='date_equal')
    assert len(means) == int(expected.sessions) and len(set(date)) == int(expected.dates)
    np.testing.assert_allclose([measured['mean'], *measured['ci95'], measured['p_date_signflip'], balanced['mean']],
                               [expected['mean'], expected.ci_low, expected.ci_high, expected.p_raw, expected.date_equal_mean],
                               rtol=0, atol=1e-12)
    return measured['p_date_signflip']


def rescore_sequences(out, scores):
    """Recalculate from the physical prediction arrays and post-seal truth."""
    manifest = pd.read_csv(out/'prediction_manifest.csv')
    keys = ['part', 'job', 'seed', 'session', 'condition']
    joined = scores.merge(manifest[keys+['path']], on=keys, validate='one_to_one')
    assert len(joined) == len(scores)
    truth_info = pd.read_csv(out/'truth_manifest.csv').set_index(['part','session'])
    worst_r2 = worst_rmse = 0.
    checked_truth = {}
    for (part,sid), records in joined.groupby(['part','session']):
        path = out/part/'truth'/f'{sid}.npz'
        with np.load(path,allow_pickle=False) as data:
            q, y = data['endpoints_s'], data['truth'].astype(np.float64)
            support = data['behavior_support_s']
        checked_truth[str(path.relative_to(ROOT))] = sha(path)
        assert truth_info.at[(part,sid),'units']=='mm/s'
        np.testing.assert_array_equal(q,np.load(out/part/'endpoints'/f'{sid}.npy'))
        if part=='A':
            archive = ROOT/truth_info.at[(part,sid),'archive_truth']
            assert sha(archive)==truth_info.at[(part,sid),'archive_sha256']
            with np.load(archive,allow_pickle=False) as old:
                for predicted, original in [(q,'endpoints_s'),(y,'truth'),(support,'behavior_support_s')]:
                    np.testing.assert_array_equal(predicted,old[original])
        total = np.sum(np.square(y-y.mean(0)),axis=0,dtype=np.float64)
        assert (total>0).all() and len(q)==len(y)
        for row in records.itertuples(index=False):
            with np.load(ROOT/row.path,allow_pickle=False) as data:
                np.testing.assert_array_equal(data['endpoints_s'],q)
                prediction = data['prediction'].astype(np.float64)
            assert prediction.shape==y.shape and len(q)==row.query_count
            sse = np.sum(np.square(y-prediction),axis=0,dtype=np.float64)
            axes = 1-sse/total
            rmse = np.sqrt(sse.sum()/(2*len(q)))
            actual, stored = [*axes,axes.mean()],[row.r2_x,row.r2_y,row.r2_mean]
            worst_r2 = max(worst_r2,float(np.max(np.abs(np.subtract(actual,stored)))))
            worst_rmse = max(worst_rmse,abs(float(rmse)-row.rmse_mm_s))
            np.testing.assert_allclose(actual, stored, atol=1e-10,rtol=0)
            np.testing.assert_allclose(rmse, row.rmse_mm_s, atol=1e-9,rtol=0)
    return dict(sequences=len(joined),truth_grids=len(checked_truth),truth_sha256=checked_truth,
                max_abs_r2_error=worst_r2,max_abs_rmse_error_mm_s=worst_rmse)


def verify(run_id):
    name = 'indy_context_calibration_' + run_id
    out, rep = ROOT / 'outputs/reaching' / name, ROOT / 'reports' / name
    # Target truth is permitted only after model, prediction and delivery seals pass.
    done = read(out/'queue/verified_delivery.json')
    assert done['status'] == 'complete' and done['exit_code'] == 0
    assert done['audit_sha256'] == sha(rep/'completion_audit.json') and done['report_sha256'] == sha(rep/'REPORT.md')
    seals = [out/'protocol_lock.json', out/'models_sealed.json', out/'predictions_sealed.json',
             out/'scores_complete.json', rep/'completion_audit.json']
    checked = {}
    for path in seals:
        seal = read(path)
        for p, expected_hash in seal['files'].items():
            original = checked.get(p)
            if original is None:
                original = checked[p] = sha(ROOT/p)
            if original != expected_hash:
                raise ValueError(f'Changed delivery artifact {p}')
    scores = pd.read_csv(out/'scores_all_seeds.csv', dtype={'date':str})
    assert scores.part.value_counts().to_dict() == {'A':999,'B':4320}
    assert not scores.duplicated(['part','session','seed','condition']).any()
    assert (scores.groupby(['part','session','condition']).seed.nunique() == 3).all()
    rx, ry = 1-scores.sse_x/scores.sst_x, 1-scores.sse_y/scores.sst_y
    rmse = np.sqrt((scores.sse_x+scores.sse_y)/(2*scores.query_count))
    for actual, stored in [(rx,scores.r2_x),(ry,scores.r2_y),((rx+ry)/2,scores.r2_mean),(rmse,scores.rmse_mm_s)]:
        np.testing.assert_allclose(actual,stored,rtol=1e-12,atol=1e-12)
    gens = {1:'G1_static',4:'G4_fixed_source_mask',5:'G5_fixed_self_mask',6:'G6_joint_self_mask'}
    def b(n,g,code):
        return f'n{n}.{gens[g]}.one.{code}'
    a = ['six_context_residual.one.day','six_context_residual.one.mean',
         'six_context_full.one.day','six_context_full.one.mean']
    pairs = [('A_Cres-Cfull','A',a),('B6_G5-G4','B',[b(6,5,'day'),b(6,4,'day')]),
             ('B_G6sources','B',[b(6,5,'day'),b(6,1,'static')]),
             ('B_G6sources-G1source','B',[b(6,5,'day'),b(6,1,'static'),b(1,5,'day'),b(1,1,'static')]),
             ('B6_C5-C6','B',[b(6,5,'day'),b(6,5,'mean'),b(6,6,'day'),b(6,6,'mean')])]
    primary = pd.read_csv(rep/'primary_comparisons.csv').set_index('comparison')
    assert set(primary.index) == {k for k,_,_ in pairs}
    pvalues = [single_contrast(scores[scores.part == part], arms, [1,-1,-1,1][:len(arms)], primary.loc[key])
               for key, part, arms in pairs]
    np.testing.assert_allclose(holm(pvalues), primary.loc[[p[0] for p in pairs]].p_holm, rtol=0, atol=1e-12)
    stages = pd.read_csv(out/'B/checkpoints.csv')
    assert len(stages[stages.stage=='base']) == 3 and len(stages[stages.stage!='base']) == 36
    assert (stages.effective_exposures == stages.step*192).all()
    assert (stages.attempted_exposures >= stages.effective_exposures).all()
    assert len(pd.read_csv(out/'B/actual_budget_by_session.csv'))==129
    meta = pd.read_csv(rep/'figure_date_values.csv')
    assert len(meta) == 28 and len(pd.read_csv(rep/'figure_effect_values.csv')) == 9
    for filename in ['paired_dates.png','code_effects.png']:
        with Image.open(rep/filename) as im:
            assert im.width >= 1000 and im.height >= 650
            im.verify()
    assert (out/'queue').is_dir() and any(p.read_text().strip()=='0' for p in (out/'queue').glob('launcher_*.exitcode'))
    rescore = rescore_sequences(out,scores)
    return dict(status='passed',utc=datetime.now(timezone.utc).isoformat(),files_checked=len(checked),
                score_rows=len(scores),primary_contrasts=len(pairs),figures=2,
                queue_report_sha256=sha(rep/'REPORT.md'),verifier_sha256=sha(Path(__file__)),independent_rescore=rescore)


def certify_publication(run_id, result):
    name='indy_context_calibration_'+run_id
    rep=ROOT/'reports'/name/'final'/'REPORT.md'
    out=ROOT/'outputs/reaching'/name
    evidence=out/'delivery'
    gpu=read(evidence/'gpu_replay.json')
    assert gpu['status']=='passed' and len(gpu['checks'])==27
    assert gpu['script_sha256']==sha(ROOT/'tools/replay_indy_calibration_gpu.py')
    assert (evidence/'gpu_replay.exitcode').read_text().strip()=='0'
    assert gpu['target_label_reads']==gpu['target_gradient_steps']==0
    for part in ('A','B'):
        accesses=[json.loads(line) for line in (evidence/f'{part}_gpu_replay_access.jsonl').read_text().splitlines()]
        assert accesses and all(a['kind']=='neural' for a in accesses)
    raw=pd.read_csv(out/'scores_all_seeds.csv',dtype={'date':str})
    b=raw[raw.part=='B'].pivot(index=['session','date','seed'],columns='condition',values='r2_mean')
    fixed,source,joint='n6.G5_fixed_self_mask.one.','n6.G4_fixed_source_mask.one.','n6.G6_joint_self_mask.native.'
    current_gain=b[fixed+'day']-b[fixed+'mean']
    source_gain=b[source+'day']-b[source+'mean']
    mean_change=b[fixed+'mean']-b[source+'mean']
    closure=b[fixed+'day']-b[source+'day']-(current_gain-source_gain+mean_change)
    assert float(closure.abs().max())<1e-12
    terms={'fixed_minus_joint_day_minus_source_mean_at_native_gates':current_gain-(b[joint+'day']-b[joint+'mean']),
           'self_scaled_minus_source_scaled_using_checkpoint_source_means':mean_change}
    descriptions={}
    for name,values in terms.items():
        by_session=values.groupby(['session','date']).mean()
        descriptions[name]=clustered_pair(by_session.to_numpy(),by_session.index.get_level_values('date').to_numpy())
    diagnostic=dict(analysis='descriptive follow-up to native-gate direction and source-mean decomposition',
                    scores_sha256=sha(out/'scores_all_seeds.csv'),primary_Holm_family_size=5,
                    identity_max_abs_r2_error=float(closure.abs().max()),effects=descriptions)
    temporary=evidence/'interpretation_checks.json.tmp'
    temporary.write_text(json.dumps(diagnostic,indent=2)+'\n')
    temporary.replace(evidence/'interpretation_checks.json')
    links=re.findall(r'\]\(([^)]+)\)',rep.read_text())
    for link in links:
        assert (rep.parent/link).is_file(),link
    result.update(published_report=str(rep.relative_to(ROOT)),published_report_sha256=sha(rep),
                  published_local_links=len(links),gpu_replay_sha256=sha(evidence/'gpu_replay.json'),
                  replayed_block_conditions=len(gpu['checks']),gpu_max_batch_order_error_mm_s=max(row['reordered_max_mm_s'] for row in gpu['checks']),
                  diagnostics_sha256=sha(evidence/'interpretation_checks.json'))
    temp=evidence/'final_verification.json.tmp'
    temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    temp.replace(evidence/'final_verification.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',default='20261125')
    parser.add_argument('--receipt',action='store_true',help='Verify the final report and save the publication receipt.')
    args=parser.parse_args()
    result=verify(args.run_id)
    if args.receipt:
        certify_publication(args.run_id,result)
    display={k:v for k,v in result.items() if k!='independent_rescore'}
    display['independent_rescore']={k:v for k,v in result['independent_rescore'].items() if k!='truth_sha256'}
    print(json.dumps(display,indent=2))
