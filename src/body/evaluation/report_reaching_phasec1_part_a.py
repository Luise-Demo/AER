"""Generate Part A decisions and figures exclusively from sealed development results."""
from __future__ import annotations

import argparse
from src.body.utils import artifact_json as json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.body.data.odoherty_reaching import load_config
from src.body.data.reaching_phasec import digest, read_json, write_json, write_csv
from src.body.evaluation.reaching_phasec1_probes import session_means, paired_stats, add_bh, json_finite
from src.body.evaluation.run_reaching_phasec1_diagnostics import require_part_a_training
from src.body.evaluation.reaching_phasec1_costs import accounting
from src.body.trainers.reaching_phasec1 import timestamp


LABELS = {'frozen_m6':'Frozen M6','target_stat':'Target-stat','old_oe':'Old OE',
    'gru_current_full_11':'GRU-current full','gru_future_full_11':'GRU-future full',
    'gru_current_projection_only_11':'GRU-current projection','gru_future_projection_only_11':'GRU-future projection',
    'gru_current_observation_only_1':'GRU-current O only','gru_future_observation_only_1':'GRU-future O only',
    'frozen_gru_current':'Frozen GRU-current','frozen_gru_future':'Frozen GRU-future'}


def choose_part_b_priority(historical_projection_increment_with_o: float,
                           retrained_projection_increment_with_o: float,
                           retrained_projection_ci_low: float, q_value: float) -> list[str]:
    # Primary E-v2 retains O: judge projection's conditional contribution with O present.
    supported=(historical_projection_increment_with_o>0 and
               retrained_projection_increment_with_o>0 and retrained_projection_ci_low>0 and q_value<.05)
    return ['E2','E1','E6','E3','E4','E5'] if supported else ['E6','E1','E2','E3','E4','E5']


def markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    def cell(value):
        if value is None or (isinstance(value,(float,np.floating)) and not np.isfinite(value)):
            return 'undefined'
        if isinstance(value,(float,np.floating)):
            return f'{value:.{digits}f}'
        return str(value).replace('|','/')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |'] +
        ['| '+' | '.join(cell(row[c]) for c in columns)+' |' for _,row in frame.iterrows()])


def endpoint(table: pd.DataFrame, method: str, horizon: int, seconds: int = 60) -> pd.DataFrame:
    return table[(table.method==method)&(table.horizon_ms==horizon)&
                 (table.context_seconds==seconds)&(table.context_style=='first')]


def comparison(table: pd.DataFrame, a: str, b: str, horizon: int,
               *, value: str = 'mean_r2', seconds: int = 60, **kwargs) -> dict:
    return dict(method_a=a,method_b=b,horizon_ms=horizon,context_seconds=seconds,
        value=value,**paired_stats(endpoint(table,a,horizon,seconds),endpoint(table,b,horizon,seconds),value=value,**kwargs))


def diagnostic_comparisons(frame: pd.DataFrame, *, samples: int, seed: int) -> list[dict]:
    records=[]
    pairs=[('gru_current_full_11','old_oe',0),('gru_current_full_11','frozen_gru_current',0),
           ('old_oe','frozen_m6',0)]
    pairs += [(a,b,h) for a,b in [('gru_future_full_11','old_oe'),
                                ('gru_future_full_11','frozen_gru_future')]
              for h in (64,128,256)]
    for a,b,h in pairs:
        reduced=session_means(frame,value='source_linear_probe_r2')
        records.append(comparison(reduced,a,b,h,value='source_linear_probe_r2',samples=samples,seed=seed))
    for value in ['mean_mismatch_rms','covariance_mismatch']:
        for a,b in [('gru_current_full_11','old_oe'),('gru_future_full_11','old_oe'),
                    ('gru_current_full_11','frozen_gru_current'),('gru_future_full_11','frozen_gru_future'),
                    ('old_oe','frozen_m6')]:
            local=frame[(frame.context_seconds==60)&(frame.horizon_ms==0)&frame.method.isin([a,b])]
            reliability=local.groupby(['method','fold_id','session_id']).behavior_conditioned_reliable.agg(['all','count'])
            eligible=reliability[(reliability['all'])&(reliability['count']==3)]
            sets=[set(eligible.loc[m].index) if m in eligible.index.get_level_values('method') else set() for m in (a,b)]
            shared=sets[0]&sets[1]
            if len(shared)<3:
                records.append(dict(method_a=a,method_b=b,horizon_ms=0,context_seconds=60,value=value,
                    n_sessions=len(shared),evidence='insufficient_evidence',reason='fewer than three jointly reliable sessions'))
                continue
            good=local[[tuple(x) in shared for x in local[['fold_id','session_id']].to_numpy()]]
            reduced=session_means(good,value=value)
            records.append(comparison(reduced,a,b,0,value=value,samples=samples,seed=seed))
    add_bh(records)
    for r in records:
        lower=r['value'] in ('mean_mismatch_rms','covariance_mismatch')
        r['favorable_direction']='negative' if lower else 'positive'
        if 'ci_low' not in r:
            continue
        favorable=r['ci_high']<0 if lower else r['ci_low']>0
        opposite=r['ci_low']>0 if lower else r['ci_high']<0
        r['evidence']='supported' if favorable and r['bh_q']<.05 else 'not_supported' if opposite else 'insufficient_evidence'
    return records


def diagnostic_answer(records: list[dict], a: str, b: str, value: str, h: int = 0) -> str:
    r=next(r for r in records if (r['method_a'],r['method_b'],r['value'],r['horizon_ms'])==(a,b,value,h))
    if 'mean_delta' not in r:
        return f'{a}−{b}：{r["evidence"]}（仅 {r["n_sessions"]} 个共同可靠 sessions）'
    return f'{a}−{b}：delta={r["mean_delta"]:+.4f}，95% CI [{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}]，q={r["bh_q"]:.4g}，n={r["n_sessions"]}；{r["evidence"]}'


def draw_paired(ax, frame: pd.DataFrame, methods: list[str], value: str, title: str) -> None:
    pivot = frame.pivot(index='session_id',columns='method',values=value).reindex(columns=methods)
    for _,row in pivot.iterrows():
        ax.plot(range(len(methods)),row.to_numpy(float),color='#8d9aa5',alpha=.30,lw=.7)
    ax.plot(range(len(methods)),pivot.mean(0),'-o',color='#135c8a',lw=2,ms=5)
    ax.set_xticks(range(len(methods)),[LABELS.get(m,m.replace('gru_future_objective_','')) for m in methods],
                  rotation=40,ha='right',fontsize=8)
    ax.set_title(title,fontsize=11); ax.set_ylabel(value.replace('_',' ')); ax.grid(axis='y',alpha=.2)


def figures(root: Path, main: pd.DataFrame, knockout: pd.DataFrame, diagnostic: pd.DataFrame) -> list[Path]:
    paths = []
    def save(fig,name):
        path=root/name; fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig); paths.append(path)
    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    for ax,(kind,h) in zip(axes,[('gru_current',0),('gru_future',128),('gru_future',256)]):
        data=knockout[(knockout.backbone==kind)&(knockout.horizon_ms==h)&(knockout.context_seconds==60)]
        data=data.groupby(['session_id','condition'],as_index=False).mean_r2.mean().rename(columns={'condition':'method'})
        draw_paired(ax,data,['both_off','minus_projection','minus_observation','full'],'mean_r2',f'Historical {kind}, {h} ms')
    save(fig,'G1_context_gru_knockout.png')
    fig,axes=plt.subplots(1,3,figsize=(17,5.2))
    for ax,(kind,h) in zip(axes,[('current',0),('future',128),('future',256)]):
        data=main[(main.horizon_ms==h)&(main.context_seconds==60)&(main.context_style=='first')]
        methods=['frozen_m6','target_stat','old_oe',f'gru_{kind}_observation_only_1',
                 f'gru_{kind}_projection_only_11',f'gru_{kind}_full_11']
        draw_paired(ax,data[data.method.isin(methods)],methods,'mean_r2',f'Development {kind}, {h} ms')
    save(fig,'G2_context_gru_restricted_modules.png')
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,(kind,h) in zip(axes,[('current',0),('future',128),('future',256)]):
        methods=[f'gru_{kind}_full_6',f'gru_{kind}_full_11']
        data=main[(main.horizon_ms==h)&(main.context_seconds==60)&(main.context_style=='first')&main.method.isin(methods)]
        draw_paired(ax,data,methods,'mean_r2',f'{kind}, {h} ms; active outputs')
        ax.set_xticks([0,1],['6','11'],rotation=0); ax.set_xlabel('Nominal current-active outputs')
    save(fig,'G3_gru_dof_curve.png')
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    methods=['gru_future_full_11']+[f'gru_future_objective_{v}' for v in
        ('current','h128','h256','h128_h256','h64_h128_h256','dense')]
    for ax,h in zip(axes,[0,128,256]):
        data=main[(main.horizon_ms==h)&(main.context_seconds==60)&(main.context_style=='first')&main.method.isin(methods)]
        draw_paired(ax,data,methods,'mean_r2',f'Outer objective; evaluated at {h} ms')
    save(fig,'G4_gru_objective_ablation.png')
    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    methods=[m for m in LABELS if m in set(diagnostic.method)]
    for ax,value in zip(axes,['mean_mismatch_rms','covariance_mismatch']):
        data=diagnostic[(diagnostic.horizon_ms==0)&(diagnostic.context_seconds==60)]
        reliable=data.groupby(['method','fold_id','session_id']).behavior_conditioned_reliable.all()
        keys=set(reliable[reliable].index)
        data=data[[tuple(x) in keys for x in data[['method','fold_id','session_id']].to_numpy()]]
        reduced=session_means(data,value=value)
        draw_paired(ax,reduced,methods,value,'Reliable behavior-bin geometry only')
    save(fig,'G5_mean_covariance_geometry.png')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for method in methods:
        reduced=session_means(diagnostic,value='source_linear_probe_r2')
        data=reduced[(reduced.method==method)&(reduced.context_seconds==60)]
        means=data.groupby('horizon_ms').source_linear_probe_r2.mean()
        axes[0].plot(means.index,means.values,'-o',label=LABELS.get(method,method),ms=3)
    axes[0].set(xlabel='Horizon (ms)',ylabel='Frozen source linear-probe R²',title='Common 16D input, source-fitted probes')
    axes[0].legend(fontsize=7); axes[0].grid(alpha=.2)
    data=diagnostic[(diagnostic.horizon_ms==0)&(diagnostic.context_seconds==60)].copy()
    data['teacher_gain']=data.teacher_next_r2-data.teacher_persistence_r2
    reduced=session_means(data,value='teacher_gain')
    draw_paired(axes[1],reduced,methods,'teacher_gain','4-ms teacher prediction vs persistence')
    axes[1].axhline(0,color='black',lw=.8)
    save(fig,'G6_source_linear_probe_transfer.png')
    return paths


def validate_canonical(root: Path) -> dict:
    validator=Path('/home/liudemao/work project/third_party/latent_validation/validate_latent_bundle.py')
    results={}
    for path in sorted((root/'canonical_latents').glob('*/latents.npz')):
        result=subprocess.run([sys.executable,str(validator),'--latents',str(path),
            '--metadata',str(path.parent/'trials.csv'),'--min-groups','2','--min-trials-per-cell','2','--strict'],
            text=True,capture_output=True)
        report=path.parent/'validation.json'
        if result.returncode or not json.loads(result.stdout)['ok']:
            raise RuntimeError(f'Canonical validation failed: {path}\n{result.stdout}\n{result.stderr}')
        report.write_text(result.stdout)
        results[str(report)]=digest(report)
    if len(results)!=8:
        raise RuntimeError('All eight diagnostic model bundles must be validated')
    write_json(root/'PART_A_CANONICAL_VALIDATION.json',dict(status='passed',at=timestamp(),
        methods=len(results),validator_sha256=digest(validator),artifact_hashes=results))
    return results


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/reaching/phaseC1_diagnostics.yaml')
    args=parser.parse_args(); config,_=load_config(args.config)
    root=Path(config['outputs']['phaseC1_root']).resolve(); spec=config['phaseC1_diagnostics']
    dependencies=require_part_a_training(root)
    completed=read_json(root/'PART_A_DIAGNOSTICS_COMPLETED.json')
    for name,expected in completed['artifact_hashes'].items():
        if digest(Path(name))!=expected:
            raise RuntimeError(f'Diagnostic artifact changed: {name}')
    dependencies.update(completed['artifact_hashes']); dependencies.update(validate_canonical(root))
    tables=['context_gru_restricted_variants.csv','gru_dof_ablation.csv','gru_matched_backbone.csv','gru_objective_ablation.csv']
    raw=pd.concat([pd.read_csv(root/p) for p in tables],ignore_index=True)
    key=['fold_id','session_id','seed','method','context_seconds','context_style','repeat','horizon_ms']
    # DOF table deliberately repeats the unchanged 11-output reference predictions.
    duplicated=raw[raw.duplicated(key,keep=False)]
    if not duplicated.empty and (duplicated.groupby(key).mean_r2.nunique()>1).any():
        raise RuntimeError('Duplicate reference predictions disagree')
    raw=raw.drop_duplicates(key); main_table=session_means(raw)
    if not (main_table.seed_count==3).all():
        raise RuntimeError('Part A final comparisons require three seeds')
    knockout=pd.read_csv(root/'context_gru_knockout.csv')
    knockout_targets=knockout[knockout.session_id!=config['phaseC1']['source_session']]
    if knockout_targets.session_id.nunique()!=22:
        raise RuntimeError('Historical target-only knockout requires 22 development target sessions')
    diagnostic=pd.read_csv(root/'gru_representation_diagnostics.csv')
    winners=read_json(root/'PART_A_RESTRICTED_WINNERS.json')['selected']
    stats=[]; options=dict(samples=spec['bootstrap_samples'],seed=spec['bootstrap_seed'])
    pairs=[(winners['current'],'gru_current_full_11',0),
           (winners['future'],'gru_future_full_11',128),(winners['future'],'gru_future_full_11',256),
           ('gru_current_observation_only_1','gru_current_full_11',0),
           ('gru_current_projection_only_11','gru_current_full_11',0),
           ('gru_current_full_11','old_oe',0),('gru_current_full_6','old_oe',0),
           ('gru_current_projection_only_11','old_oe',0),
           ('gru_current_full_11','gru_current_full_6',0),
           ('gru_future_full_11','gru_future_full_6',128),('gru_future_full_11','gru_future_full_6',256),
           ('small_gru_current_full_11','old_oe',0),('small_gru_current_full_11','gru_current_full_11',0),
           ('small_gru_future_full_11','old_oe',128),('small_gru_future_full_11','gru_future_full_11',128),
           ('small_gru_future_full_11','old_oe',256),('small_gru_future_full_11','gru_future_full_11',256),
           ('gru_future_objective_dense','gru_future_full_11',128),
           ('gru_future_objective_dense','gru_future_full_11',256)]
    for a,b,h in dict.fromkeys(pairs):
        stats.append(comparison(main_table,a,b,h,**options))
    add_bh(stats)
    diagnostic_stats=diagnostic_comparisons(diagnostic,**options)
    write_json(root/'PART_A_STATISTICS.json',json_finite(dict(primary=stats,unit='session',
        diagnostic_secondary=diagnostic_stats,BH_families='primary decoding; secondary diagnostic comparisons',
        seed_aggregation='within session first',scope='development_exploratory',old_meta_test_used=False)))
    write_csv(root/'part_a_session_summary.csv',main_table.to_dict('records'))
    accounting_path=accounting(config)
    figure_paths=figures(root,main_table,knockout_targets,diagnostic)
    def estimate(method,h=0,seconds=60):
        return float(endpoint(main_table,method,h,seconds).mean_r2.mean())
    def delta(a,b,h=0):
        record=next(r for r in stats if r['method_a']==a and r['method_b']==b and r['horizon_ms']==h)
        return f'{record["mean_delta"]:+.4f}（95% session CI [{record["ci_low"]:+.4f}, {record["ci_high"]:+.4f}]；BH q={record["bh_q"]:.4g}；{record["fraction_improved"]*100:.1f}% sessions 正增量）'
    history=knockout_targets[(knockout_targets.backbone=='gru_current')&(knockout_targets.horizon_ms==0)&(knockout_targets.context_seconds==60)]
    history=history.groupby(['session_id','condition']).mean_r2.mean().unstack()
    drops={name:float((history['full']-history[name]).mean()) for name in ['minus_observation','minus_projection']}
    total=float((history['full']-history['both_off']).mean())
    strongest=max(drops,key=drops.get)
    projection_gain=float((history['minus_observation']-history['both_off']).mean())
    fraction=projection_gain/total if abs(total)>.01 else float('nan')
    objective_means=main_table[(main_table.context_seconds==60)&(main_table.context_style=='first')&
        main_table.method.str.startswith('gru_future_objective_')].groupby(['method','horizon_ms'],as_index=False).mean_r2.mean()
    diag_summary=[]
    for method in sorted(diagnostic.method.unique()):
        d=diagnostic[(diagnostic.method==method)&(diagnostic.context_seconds==60)]
        for h in [0,64,128,256]:
            local=d[d.horizon_ms==h]
            reduced=session_means(local,value='source_linear_probe_r2')
            diag_summary.append(dict(method=method,horizon_ms=h,probe_r2=float(reduced.source_linear_probe_r2.mean())))
    diag_summary=pd.DataFrame(diag_summary)
    geometry=[]
    for method in sorted(diagnostic.method.unique()):
        local=diagnostic[(diagnostic.method==method)&(diagnostic.context_seconds==60)&(diagnostic.horizon_ms==0)]
        reliable=local.groupby(['fold_id','session_id']).behavior_conditioned_reliable.all()
        ids=set(reliable[reliable].index)
        good=local[[tuple(x) in ids for x in local[['fold_id','session_id']].to_numpy()]]
        record=dict(method=method,reliable_sessions=len(ids),total_sessions=local.session_id.nunique())
        for value in ['mean_mismatch_rms','covariance_mismatch','linear_cka','procrustes_residual']:
            record[value]=float(session_means(good,value=value)[value].mean()) if len(good) else float('nan')
        geometry.append(record)
    geometry=pd.DataFrame(geometry)
    small=read_json(root/'SMALL_BACKBONE_SELECTION.json')
    summary=main_table[(main_table.context_style=='first')&main_table.horizon_ms.isin([0,128,256])].groupby(
        ['method','context_seconds','horizon_ms'],as_index=False).mean_r2.mean()
    temporal=diagnostic[(diagnostic.context_seconds==60)&(diagnostic.horizon_ms==0)]
    temporal_summary=[]
    for method in sorted(temporal.method.unique()):
        record=dict(method=method)
        for value in ['effective_rank','effective_rank_fraction','autocorrelation','increment_rms',
                      'teacher_next_r2','teacher_persistence_r2']:
            record[value]=float(session_means(temporal[temporal.method==method],value=value)[value].mean())
        temporal_summary.append(record)
    conditional_stat=next(r for r in stats if r['method_a']=='gru_current_observation_only_1' and
                         r['method_b']=='gru_current_full_11' and r['horizon_ms']==0)
    conditional_retraining_gain=-conditional_stat['mean_delta']
    conditional_retraining_ci_low=-conditional_stat['ci_high']
    priority=choose_part_b_priority(drops['minus_projection'],conditional_retraining_gain,
                                    conditional_retraining_ci_low,conditional_stat['bh_q'])
    decision=dict(status='part_a_complete',at=timestamp(),priority=priority,all_E1_to_E6_required=True,
        E7_required=False,E8_required=False,
        hybrid_reason='No direct hidden/recurrent adaptation exists in the audited Part A model; '
                      'their necessity was not established by an attribution experiment.',
        frozen_D_required_before_final_E_lock=True,old_meta_test_used=False,
        priority_evidence=dict(projection_only_historical_gain=projection_gain,
            historical_projection_increment_with_o=drops['minus_projection'],
            retrained_projection_increment_with_o=conditional_retraining_gain,
            retrained_projection_increment_ci_low=conditional_retraining_ci_low,
            retrained_projection_increment_q=conditional_stat['bh_q'],
            priority_rule='conditional projection contribution with O retained, matching the primary Part B O setting',
            projection_retraining_current_r2=estimate('gru_current_projection_only_11'),old_oe_current_r2=estimate('old_oe')))
    body=f'''# Context-GRU advantage audit — Phase C.1 Part A

## Evidence boundary

这是一个 development/mechanistic study，不是新的独立确认性泛化实验。旧 chronological meta-test 未用于本阶段选择或诊断。三个按日期冻结的 rolling folds 共提供 11 个 fold-test sessions、9 个日期；每个主要模型 3 seeds，先在 session 内平均。折间训练集重叠且只有 Indy 一只动物，区间不能视为跨动物推断。Historical knockout 主汇总使用旧 development pool 中的 22 个 target sessions / 20 个日期，source control 单独保留在原始 CSV；它衡量旧已训练网络的路径依赖，和新 rolling-fold retraining 分开解释。

## Actual architecture

两个独立 96→32 neural context encoders 均读取 source-normalized raw counts；第二路虽然变量名为 Cz，却不读取 latent。reference/target 的相对差和绝对差与 194 个输入统计特征进入 322→38→11 head。11 个输出为 alpha_O、alpha_E 和 9 个投影系数。O 插值 mean/log-std；E 在 input projection 的 SiLU 前作用于 projected input。W_ih、W_hh、hidden 本身和所有 readout 权重均未直接适配。未来 97 heads 全冻结。11 个 nominal active outputs 的有效调制维度上界为 10，因为 alpha_E 与 coefficients 存在缩放不辨识性。实际张量和 checkpoint 哈希见 implementation audit。

![actual architecture](CONTEXT_GRU_ACTUAL_ARCHITECTURE.png)

## Main development decoding results

{markdown_table(summary,['method','context_seconds','horizon_ms','mean_r2'])}

所有 30s/60s、first/random contexts 和每个 session/seed 的结果均保存在原始 CSV/NPZ。下面的推断以 first 60s 为主；没有把 timestep 或 seed 当作独立样本。

## Paired comparisons

{markdown_table(pd.DataFrame(stats),['method_a','method_b','horizon_ms','mean_delta','ci_low','ci_high','wilcoxon_p','bh_q','fraction_improved'])}

日期簇 bootstrap 敏感性、每个 session 的 delta 和中位数见 `PART_A_STATISTICS.json`。Restricted winner 是 development-selected，相关比较为探索性。

## Representation and temporal diagnostics

{markdown_table(geometry,['method','reliable_sessions','mean_mismatch_rms','covariance_mismatch','linear_cka','procrustes_residual'])}

上表只汇总三个 seeds 均达到 ≥12 个共享行为 bins 的 sessions，实际分母已列出；每个 bin 要求 source/target 各 ≥100 个样本。跨模型有效分母可能不同，因此仅凭此表均值不能声称 paired covariance 改善。均值 RMS 消除了特征数量的直接 L2 因子；模型依然具有不同源坐标和不同结构，几何量不等于内在神经流形真值。

{markdown_table(diag_summary,['method','horizon_ms','probe_r2'])}

所有 velocity probes 都使用 source-train 拟合且冻结的 16D 输入、相同 ridge 和参数量。该结果评价线性 transfer，不是高维 hidden 的信息上限。每个模型/seed/fold 独立拟合 source-only transform，未使用 target 来对齐预测。

{markdown_table(pd.DataFrame(temporal_summary),['method','effective_rank','effective_rank_fraction','autocorrelation','increment_rms','teacher_next_r2','teacher_persistence_r2'])}

Autocorrelation/increments 为 16-ms 相邻窗口；teacher-next 为同一窗口继续观察 4-ms 神经输入后的 state，是 analysis-only teacher。只有超过 persistence 才能说该 source-fitted transition 有附加预测能力；未做模板/残差控制，不能声称 intrinsic dynamics。有效秩的 raw-support-block CI 见详细 diagnostics CSV。

## Objective audit

{markdown_table(objective_means,['method','horizon_ms','mean_r2'])}

六个 outer objectives 共用正式 future source backbone、adapter、训练 episode 和相同初始化，checkpoint selection 均使用 validation 128/256 ms。其结果不应和 source-pretraining objective audit 混为一谈。固定 validation criterion 有利于比较 checkpoint family，但可能不利于 current-only outer loss 的目标匹配；该约束预先固定并完整保留结果。

## Direct answers

1. **11 个 outputs 调哪里？** alpha_O 调输入归一化；alpha_E 与 9 coefficients 调 input projection 后、SiLU 前的低秩残差。其他直接路径不存在。
2. **哪个 knockout path 最重要？** 在 historical development current/60s 中，最大平均下降为 `{strongest}`；关闭 O 的 delta R²={drops['minus_observation']:+.4f}，关闭 projection={drops['minus_projection']:+.4f}。这是已训练网络依赖，不是重训后的最优能力。
3. **Restricted retraining 哪个最强？** current winner=`{winners['current']}`，future winner=`{winners['future']}`。Current winner−full：{delta(winners['current'],'gru_current_full_11')}。
4. **Input adaptation 解释多少 current gain？** 保留 O 时，历史 full−minus projection={drops['minus_projection']:+.4f}；重训 full−O-only={conditional_retraining_gain:+.4f}。关闭 O 时，historical projection-only−both-off={projection_gain:+.4f}，full−both-off={total:+.4f}；两者比值={fraction:.4f}（仅分母稳定时定义，不是可加的因果份额）。重新训练 projection-only−old OE：{delta('gru_current_projection_only_11','old_oe')}。两种条件回答不同问题，O 与 projection 的相互补偿使 dropout 分数不能相加成百分比。
5. **Recurrent/hidden adaptation 解释多少？** 没有直接修改 W_ih/W_hh/hidden 的路径，因此该直接归因不适用，不能编造“0% 效果”或据此否认其潜在能力。输入变化可间接改变 recurrent hidden；表征/probe 表给出这种关联，尚不能单独识别 temporal-state 因果机制。
6. **Readout adaptation 解释多少？** 原模型没有 readout adaptation；所有当前/未来 readout tensor 冻结。直接 readout 路径归因不适用。
7. **6 vs 11 active outputs？** current 11−6：{delta('gru_current_full_11','gru_current_full_6')}；future 128：{delta('gru_future_full_11','gru_future_full_6',128)}；future 256：{delta('gru_future_full_11','gru_future_full_6',256)}。6-output GRU−old OE current：{delta('gru_current_full_6','old_oe')}。
8. **Smaller backbone 后是否领先？** 仅按 encoder 参数差选择 projection={small['projection_dim']}、hidden={small['hidden_dim']}，encoder params={small['encoder_parameters']} vs M6 {small['target_m6_encoder_parameters']}；future 97 readouts 保留，total future capacity 仍未完全匹配。Small current−old OE：{delta('small_gru_current_full_11','old_oe')}；small future128−old OE：{delta('small_gru_future_full_11','old_oe',128)}；future256：{delta('small_gru_future_full_11','old_oe',256)}。
9. **Architecture 还是 objective？** Dense outer−原 matched outer 在128ms：{delta('gru_future_objective_dense','gru_future_full_11',128)}；256ms：{delta('gru_future_objective_dense','gru_future_full_11',256)}。这些成对实验能识别 outer objective 的增量，但 backbone/state维度/context输入仍不同，不能把 GRU 与 OE 的全部差距归因于单一 architecture 因素。
10. **Covariance geometry 是否更好？** 共同可靠 sessions 的 covariance paired delta（负值有利）：{diagnostic_answer(diagnostic_stats,'gru_current_full_11','old_oe','covariance_mismatch')}；{diagnostic_answer(diagnostic_stats,'gru_future_full_11','old_oe','covariance_mismatch')}。不同 feature width、source geometry 和覆盖度仍限制解释；这只是各自 source-relative mismatch 的描述性比较。
11. **Source linear-probe transfer 是否更高？** h0：{diagnostic_answer(diagnostic_stats,'gru_current_full_11','old_oe','source_linear_probe_r2')}。适配相对同一 frozen source：{diagnostic_answer(diagnostic_stats,'gru_current_full_11','frozen_gru_current','source_linear_probe_r2')}。已有 readout performance 不能替代此诊断。
12. **GRU hidden 是否更 future-predictive？** 统一 probe128：{diagnostic_answer(diagnostic_stats,'gru_future_full_11','old_oe','source_linear_probe_r2',128)}；probe256：{diagnostic_answer(diagnostic_stats,'gru_future_full_11','old_oe','source_linear_probe_r2',256)}。64-ms 与各自 frozen counterpart 对比见 secondary diagnostic statistics。Teacher-next 与 persistence 另表报告。不能把 source-linear-transfer 差异等同于全部 latent information 或真实 dynamics。
13. **下一步 E 优先进入哪里？** Part B primary 保留 O，因此使用 projection 在 O 已存在时的条件增量：历史 knockout={drops['minus_projection']:+.4f}；重训 full−O-only={conditional_retraining_gain:+.4f}，CI 下界={conditional_retraining_ci_low:+.4f}，BH q={conditional_stat['bh_q']:.4g}。据此实施顺序为 {', '.join(priority)}。无 O 的 projection-only 结果保留用于检验配合关系。E1–E6 全部保留；Part A 没有直接 hidden/recurrent 路径可证明 hybrid 必要，因此 E7/E8 条件未触发。不会预设 recurrent 胜出。Part B 只以 current 选择，冻结 F0/D0；在最终 E lock 前补 frozen-D diagnostic。

## Figures and provenance

{chr(10).join(f'![{p.stem}]({p.name})' for p in figure_paths)}

`PART_A_DIAGNOSTICS_COMPLETED.json`、`PART_A_CANONICAL_VALIDATION.json` 和所有 stage completion manifests 记录 checkpoint、indices、probe、图表输入的哈希。旧 meta-test 的任何后续 evaluation 都必须在整个设计锁定后单独标记 previously exposed / non-confirmatory。该报告仅完成 Part A；Part B/C、retrospective/Loco track 和最终完整报告尚待执行。

`part_a_parameter_accounting.csv` 保存 frozen/shared 参数、nominal current/future active outputs、实测 context latency、解析 multiply-add FLOPs 和离线训练成本。O 的 192 个 empirical neural moments 单独列出，不计作 learned head outputs；因此“6/11 DOF”仅指学习得到的 target-specific 输出预算，不等于全部 context-conditioned 数值的数量。解析 FLOPs 排除激活、统计、偏置及数据搬运，不能视为硬件计时的替代。
'''
    report=root/'CONTEXT_GRU_ADVANTAGE_REPORT.md'
    if report.exists():
        raise FileExistsError('Preserve the completed Part A report; use a versioned amendment')
    report.write_text(body)
    for path in [report,*figure_paths,accounting_path,root/'PART_A_STATISTICS.json',root/'PART_A_CANONICAL_VALIDATION.json']:
        dependencies[str(path)]=digest(path)
    decision['artifact_hashes']=dependencies
    write_json(root/'PART_A_DECISIONS.json',decision)
    print(f'Part A report completed: {report}',flush=True)


if __name__=='__main__':
    main()
