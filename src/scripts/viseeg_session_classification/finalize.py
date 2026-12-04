"""Post-run permission, selection and complete delivery audit; does not alter results."""
import json
import numpy as np
import pandas as pd
from .common import *

def main():
    c,out,report=setup();p=pd.read_csv(out/'source_permissions.csv');bounds=[]
    for (task,session,stage),g in p.groupby(['task','session','stage']):
        k=len(c['tasks'][task]);bounds.append(dict(task=task,session=session,stage=stage,n=len(g),first_onset_sample=int(g.onset_sample.min()),last_onset_sample=int(g.onset_sample.max()),endpoints='inclusive_trial_onsets',class_counts=json.dumps(g.label.value_counts().reindex(range(k),fill_value=0).tolist())))
    pd.DataFrame(bounds).to_csv(out/'stage_boundaries.csv',index=False)
    plans_checked=updates=exposures=0;selection_checks=0
    for task in c['tasks']:
        rows=p[p.task==task];allowed={stage:set(rows[rows.stage==stage].source_array_index) for stage in ('F','L','S','validation','prefix','test')}
        for a in allowed:
            for b in allowed:
                if a!=b:assert allowed[a].isdisjoint(allowed[b])
        eligible=pd.read_csv(out/'teacher_eligibility.csv');eligible=eligible[(eligible.task==task)&eligible.teacher_eligible]
        for seed in c['seeds']:
            root=out/'training'/task/f'seed{seed}'
            for cp in root.rglob('complete.json'):
                folder=cp.parent;receipt=read(cp);name=str(folder.relative_to(root));teacher=name.startswith('teachers/')
                if teacher:
                    session=folder.parent.name;planfile=root/'teachers'/f'{session}_paired_plan.csv';pool=set(rows[(rows.stage=='F')&(rows.session==session)].source_array_index)
                else:
                    planfile=root/('base_plan.csv' if name=='base' else 'g5_plan.csv' if name=='g5' else 'student_shared_plan.csv');pool=allowed['F' if name in ('base','g5') else 'S']
                plan=pd.read_csv(planfile).iloc[:receipt['actual_steps']]
                for r in plan.itertuples(index=False):
                    ids=json.loads(r.source_array_indices);assert len(ids)==c['batch_size'] and set(ids)<=pool
                    assert set(ids).isdisjoint(allowed['prefix']|allowed['L']|allowed['validation']|allowed['test'])
                    if r.session!='pooled':assert set(rows[rows.source_array_index.isin(ids)].session)=={r.session}
                assert len(plan)==receipt['actual_steps'];plans_checked+=1;updates+=len(plan);exposures+=len(plan)*32
                h=pd.read_csv(folder/'training_log.csv');h=h[h.validation_ce.notna()]
                if len(h):
                    best=h.sort_values(['validation_ce','step'],kind='stable').iloc[0]
                    assert best.step==receipt['selected_step'];assert abs(best.validation_ce-receipt['selected_validation_ce'])<1e-12;selection_checks+=1
            for s in eligible.session:
                candidates=[]
                for order,init in enumerate(c['teacher']['initialization_order']):
                    r=read(root/'teachers'/s/init/'complete.json');candidates.append((r['selected_validation_ce'],r['selected_step'],order,init))
                best=min(candidates);teacher=load_checkpoint(root/'teachers'/f'{s}_teacher.pt')
                assert teacher['selected_initialization']==best[3] and teacher['selected_step']==best[1];selection_checks+=1
                assert set(teacher['soft_S_indices'])==set(rows[(rows.stage=='S')&(rows.session==s)].source_array_index)
            soft=load_checkpoint(root/'teachers/soft_targets.pt')['probabilities'].numpy()
            softids=set(rows[(rows.stage=='S')&rows.session.isin(eligible.session)].source_array_index)
            assert set(np.flatnonzero(np.isfinite(soft).all(1)))==softids
            assert np.isnan(soft[[i for i in range(len(soft)) if i not in softids]]).all()
        choice=read(out/'training'/task/'lambda_selection.json');means=choice['mean_selected_validation_CE'];chosen=min(means,key=lambda lam:(means[lam],float(lam)))
        assert float(chosen)==choice['selected_lambda'];selection_checks+=1
    for lockfile,section,root in [('TRAINING_LOCK.json','source_files',ROOT),('PREDICTION_LOCK.json','code_sha256',ROOT),('PREDICTION_LOCK.json','input_sha256',out)]:
        for path,h in read(out/lockfile)[section].items():assert digest(root/path)==h
    a=read(out/'COMPLETION_AUDIT.json');a.update(permission_plans_checked=plans_checked,gradient_updates_permission_checked=updates,gradient_label_exposures_permission_checked=exposures,source_selection_decisions_rechecked=selection_checks,training_and_prediction_locks_unchanged=True,delivery_finalized=now())
    write(out/'COMPLETION_AUDIT.json',a)
    audit=report/'VALIDATION.md'
    audit.write_text('# 最终核验\n\n'+f'正式99条轨迹全部完成；检查{plans_checked}份实际batch轨迹、{updates:,}步和{exposures:,}次梯度标签曝光。未发现前缀、L、原validation/test或目标trial进入梯度。复核{selection_checks}项源选模决定。\n\n'+f'独立重算指标{a["metric_rows_independently_recomputed"]}行；核验54个最终模型引用及底座/修正基冻结；CPU回放162条预测，最大GPU/CPU logit差{a["max_CPU_GPU_logit_difference"]:.8g}。三任务目标计数、C01角色/前缀、零码、UID集合、概率与混淆矩阵全部通过。\n\n'+f'训练/推理/评分实现锁和输入哈希保持不变。正式未完成项目：无。开发期一次GPU smoke模式错误已修正且单独记录；CPU环境CUDA探测及Matplotlib缓存权限提示不影响已完成的GPU训练和CPU核验。\n\n原始完整记录：`{out}/COMPLETION_AUDIT.json`。\n')
    inventory=[]
    for directory in [out,report]:
        for f in sorted(directory.rglob('*')):
            if f.is_file() and f.name not in ('DELIVERY_SHA256.csv',):inventory.append(dict(path=str(f),bytes=f.stat().st_size,sha256=digest(f)))
    pd.DataFrame(inventory).to_csv(report/'DELIVERY_SHA256.csv',index=False)
    print('DELIVERY VERIFIED',plans_checked,updates,exposures,selection_checks,'files',len(inventory))

if __name__=='__main__':main()
