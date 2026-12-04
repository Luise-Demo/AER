"""Standalone scientific figures; resample sessions after averaging model seeds."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from src.body.data.reaching_phasec import read_json
from src.body.data.reaching_phasec3 import configuration,panel
from src.body.trainers.reaching_phasec3 import fit_path

COLORS={'GRU':'#286d9e','TCN':'#ca6838'}


def save(fig,root: Path,name: str,*,note: str|None=None) -> None:
    destination=root/'figures';destination.mkdir(exist_ok=True)
    if note:
        fig.text(.5,.008,note,ha='center',fontsize=8,color='#555555')
    fig.tight_layout(rect=(0,.035 if note else 0,1,1))
    fig.savefig(destination/name,dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)


def session_curve(ax,rows: pd.DataFrame,metric: str,*,x: str='horizon_ms',label_suffix: str='',
                  linestyle: str='-',alpha: float=.13) -> None:
    if rows.empty:
        raise ValueError(f'No figure data:{metric}')
    for encoder,group in rows.groupby('encoder'):
        cells=group.groupby(['session_id',x],as_index=False)[metric].mean()
        means=[];low=[];high=[];locations=sorted(cells[x].unique())
        for position in locations:
            values=cells[cells[x].eq(position)][metric].to_numpy()
            assert len(values)==12 and np.isfinite(values).all()
            boot=values[np.random.default_rng(20260914).integers(0,len(values),(5000,len(values)))].mean(1)
            means.append(values.mean());low.append(np.quantile(boot,.025));high.append(np.quantile(boot,.975))
        ax.plot(locations,means,marker='o',ms=4,color=COLORS[encoder],linestyle=linestyle,
            label=encoder+label_suffix)
        ax.fill_between(locations,low,high,color=COLORS[encoder],alpha=alpha)
    ax.set_xlabel('Future horizon (ms)' if x=='horizon_ms' else 'Input history (ms)')
    ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)


def semantics(root: Path) -> None:
    audit=read_json(root/'gru_hidden_state_numerical_audit.json');assert audit['status']=='passed'
    cases=audit['cases'];fig,axes=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[1.15,1.]})
    ax=axes[0];ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    ax.set_title('M3/M6: independent finite-window state inference',fontsize=11)
    for yy,label in ((.7,'Query t'),(.35,'Query t + 4 ms')):
        ax.text(.01,yy+.13,label,fontsize=11,fontweight='bold')
        for xx,width,text,color in ((.01,.19,'h0 = 0','#dfeaf1'),(.29,.39,'100 neural bins\nGRU recurrence inside window','#e8eef3'),
                                   (.78,.2,'16D z\nlinear readout','#f4e7dc')):
            ax.add_patch(FancyBboxPatch((xx,yy-.04),width,.14,boxstyle='round,pad=.012',fc=color,ec='#bcc5cd'))
            ax.text(xx+width/2,yy+.03,text,ha='center',va='center',fontsize=9)
        for start,end in ((.21,.28),(.7,.77)):
            ax.annotate('',(end,yy+.025),(start,yy+.025),arrowprops={'arrowstyle':'->','color':'#444444'})
    ax.text(.5,.13,'No hidden state passes between queries.\nShared input bins still create temporal overlap.',
        ha='center',fontsize=10,color='#444444')
    ax=axes[1];indices=np.arange(len(cases))
    ax.scatter(indices,[c['hidden_batch_max_abs'] for c in cases],label='Batch-size numerical difference',color='#286d9e')
    ax.scatter(indices,[c['carry_positive_control_max_abs'] for c in cases],label='Deliberate hidden-carry control',color='#ca6838',marker='x')
    ax.axhline(2e-6,color='#666666',ls=':',label='Fixed absolute tolerance: 2e-6')
    labels=[('M3' if c['model']=='m3_no_dynamics' else 'M6' if c['model']=='m6_nonlinear_future' else
             'Direct-F' if c['model']=='direct_future' else 'Direct-C')+f" s{c['seed']}" for c in cases]
    ax.set_xticks(indices,labels,rotation=65,ha='right',fontsize=8)
    ax.set_yscale('log');ax.set_ylabel('Maximum absolute hidden difference')
    ax.set_title('12 original checkpoints: reset semantics passed',fontsize=11);ax.legend(fontsize=8,loc='center right')
    ax.grid(axis='y',alpha=.18)
    save(fig,root,'G1_GRU_state_semantics.png',note='Same-size query reordering/intervening calls: bitwise equal. TF32 disabled; manual carry is a positive control.')


def current_figures(root: Path) -> None:
    assert read_json(root/'SOURCE_C_ANALYSIS_COMPLETE.json')['status']=='completed'
    tables=[]
    for family in ('C','D','F'):
        path=root/f'source_{family}_test_performance.csv'
        if path.exists():
            table=pd.read_csv(path);tables.append(table[table.horizon_ms.eq(0)])
    current=pd.concat(tables,ignore_index=True);families=sorted(current.family.unique())
    fig,axes=plt.subplots(1,len(families),figsize=(4*len(families),4.3),squeeze=False,sharey=True)
    for ax,family in zip(axes[0],families):
        cells=current[current.family.eq(family)].groupby(['session_id','encoder']).mean_r2.mean().unstack()
        for _,row in cells.iterrows():
            ax.plot([0,1],row[['GRU','TCN']],color='#a5a5a5',alpha=.5,lw=.8)
        for index,encoder in enumerate(('GRU','TCN')):
            ax.scatter(np.full(len(cells),index),cells[encoder],c=COLORS[encoder],s=24,zorder=3)
            ax.scatter(index,cells[encoder].mean(),c='black',marker='_',s=300,zorder=4)
        ax.set_xticks([0,1],['GRU','TCN']);ax.set_title({'C':'Current only','D':'Direct future','F':'Explicit F'}[family])
        ax.grid(axis='y',alpha=.2);ax.set_xlim(-.35,1.35)
    axes[0,0].set_ylabel('Current behavior R²')
    note='12 Indy sessions; three seeds averaged within session. Lines connect the same session.'
    save(fig,root,'G2_GRU_vs_TCN_current.png',note=note)
    acf=pd.read_csv(root/'latent_autocorrelation.csv');fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,mode in zip(axes,('raw','train_whitened')):
        session_curve(ax,acf[acf.normalization.eq(mode)],'autocorrelation_mean')
        ax.set_title('Original coordinates' if mode=='raw' else 'Train-whitened coordinates')
        ax.set_ylabel('Mean dimension-wise latent correlation');ax.axvline(428,color='#666666',ls=':',lw=1)
        ax.legend()
    save(fig,root,'G3_latent_autocorrelation_by_encoder.png',note='Current-only models. Shading: session bootstrap 95% CI. Strict raw-support non-overlap starts at 428 ms.')
    linear=pd.read_csv(root/'latent_linear_predictability.csv')
    fig,ax=plt.subplots(figsize=(6.8,4.3));subset=linear[linear.horizon_ms.isin([400,428,512])]
    session_curve(ax,subset[subset.probe.eq('concatenated')],'latent_mean_r2',label_suffix=' linear')
    session_curve(ax,subset[subset.probe.eq('identity_persistence')],'latent_mean_r2',label_suffix=' persistence',linestyle='--',alpha=.06)
    ax.set_xticks([400,428,512]);ax.set_ylabel('Future-state mean R²');ax.legend(fontsize=8)
    save(fig,root,'G4_nonoverlap_latent_predictability.png',note='Train-fitted probes; validation-only ridge selection. 400 ms retains 24 ms of raw count support overlap.')
    history=pd.read_csv(root/'latent_history_sufficiency.csv');fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,variant in zip(axes,('concatenated','train_PCA16','past_shuffled')):
        subset=history[history.probe.eq(variant)&history.horizon_ms.isin([128,256,400,428,512])]
        for length,linestyle in ((2,'--'),(4,'-')):
            session_curve(ax,subset[subset.history_queries.eq(length)],'history_gain_r2',
                label_suffix=f' past{length-1}',linestyle=linestyle,alpha=.07)
        ax.axhline(0,color='#555555',lw=.8);ax.set_title(variant.replace('_',' '));ax.legend(fontsize=7)
    axes[0].set_ylabel('History gain over single-state probe (R²)')
    save(fig,root,'G5_history_sufficiency_gain.png',note='History states are independent queries. Concatenation adds parameters and up to 12 ms of observed input support.')


def flow_figures(config: dict,root: Path) -> None:
    gain=pd.read_csv(root/'explicitF_pure_gain.csv');fig,ax=plt.subplots(figsize=(6.5,4))
    session_curve(ax,gain,'pure_F_gain_r2');ax.axhline(0,color='#555555',lw=.8)
    ax.set_ylabel('Pure F gain: learned − identity R²');ax.legend()
    note='12 sessions; three seeds averaged within session; session bootstrap 95% CI.'
    save(fig,root,'F1_PureFGain_GRU_vs_TCN.png',note=note)
    transitions=pd.read_csv(root/'explicitF_transition_diagnostics.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,mode in zip(axes,('raw','train_standardized')):
        session_curve(ax,transitions[transitions.normalization.eq(mode)],'step_ratio')
        ax.axhline(1,color='#666666',ls=':',lw=1);ax.set_ylabel('Mean F displacement / mean teacher displacement')
        ax.set_title(mode.replace('_',' '));ax.legend()
    save(fig,root,'F2_StepRatio_GRU_vs_TCN.png',note=note)
    fig,axes=plt.subplots(1,2,figsize=(10,4));raw=transitions[transitions.normalization.eq('raw')]
    for ax,metric,title in zip(axes,('cosine_mean','behavior_cosine_mean'),('Full latent','Decoder-sensitive')):
        session_curve(ax,raw,metric);ax.set_title(title);ax.set_ylabel('Mean transition cosine');ax.legend()
    save(fig,root,'F3_transition_cosine_GRU_vs_TCN.png',note=note)
    direct=pd.read_csv(root/'explicitF_vs_direct_future.csv');fig,ax=plt.subplots(figsize=(6.5,4))
    session_curve(ax,direct,'explicit_F_advantage_r2');ax.axhline(0,color='#555555',lw=.8)
    ax.set_ylabel('Explicit F − direct future R²');ax.legend()
    save(fig,root,'F4_explicitF_vs_direct_future_by_encoder.png',note=note)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,encoder in zip(axes,('GRU','TCN')):
        for metric,linestyle in (('identity',':'),('learned','-'),('teacher','--')):
            session_curve(ax,gain[gain.encoder.eq(encoder)],metric,label_suffix=' '+metric,linestyle=linestyle,alpha=.06)
        ax.set_title(encoder);ax.set_ylabel('Future behavior R²');ax.legend(fontsize=8)
    save(fig,root,'F5_teacher_gap_by_encoder.png',note='Teacher reads future neural observations through an independent fixed window; it is a diagnostic reference, not a guaranteed bound.')
    rows=[]
    for session in panel(config):
        for encoder in ('GRU','TCN'):
            for seed in (0,1,2):
                path=fit_path(root,session,encoder,'F',seed,400)/'diagnostics'/'residual_details.npz'
                with np.load(path,allow_pickle=False) as stored:
                    for lag,acf in zip(stored['raw_acf_lags'],stored['raw_acf_per_dimension']):
                        rows.append(dict(session_id=session,encoder=encoder,seed=seed,horizon_ms=int(lag)*4,
                            mean_acf=float(acf.mean()),mean_abs_acf=float(np.abs(acf).mean())))
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,('mean_acf','mean_abs_acf')):
        session_curve(ax,pd.DataFrame(rows),metric);ax.set_ylabel(metric.replace('_',' '));ax.set_xlabel('Residual lag (ms)');ax.legend()
    save(fig,root,'F6_residual_ACF_by_encoder.png',note='One-step model-state residual: independent teacher z(t+4 ms) − F(z(t)).')
    statistics=read_json(root/'encoder_F_interaction_statistics.json')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
    for ax,name,title in zip(axes,('recurrence_interaction','F_vs_direct_interaction'),
                             ('Interaction in Pure F gain','Interaction in F − direct')):
        records=statistics['primary'][name]
        for row in records:
            h=row['horizon_ms'];mean=row['mean_delta']
            ax.errorbar(mean,h,xerr=[[mean-row['ci_low']],[row['ci_high']-mean]],fmt='o',color='#4b5676',capsize=4)
        ax.axvspan(-.01,.01,color='#d4e4d3',alpha=.6,label='±0.01 equivalence region')
        ax.axvline(0,color='#555555',lw=.8);ax.set_yticks([128,256]);ax.set_title(title,fontsize=11)
        ax.set_xlabel('TCN − GRU interaction (R²)');ax.legend(fontsize=8,loc='best');ax.grid(axis='x',alpha=.15)
    axes[0].set_ylabel('Future horizon (ms)')
    save(fig,root,'F8_encoder_F_interaction_summary.png',note='Paired session differences, seed means, bootstrap 95% CI. Non-significance alone does not establish equivalence.')


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('semantics','current','flow','history'),required=True)
    args=parser.parse_args();config,root=configuration()
    plt.rcParams.update({'font.size':10,'axes.titleweight':'medium','axes.labelsize':10,'legend.frameon':False})
    if args.stage=='semantics' or not (root/'figures'/'G1_GRU_state_semantics.png').exists():
        semantics(root)
    if args.stage in ('current','flow'):
        current_figures(root)
    if args.stage=='flow':
        flow_figures(config,root)
    if args.stage=='history':
        table=pd.read_csv(root/'history_length_sensitivity.csv')
        choices=[('latent_autocorrelation',128,'raw','observed_state','Latent correlation at128ms'),
            ('linear_latent_predictability_r2',512,'train_standardized','concatenated','State predictability at512ms'),
            ('pure_F_gain_r2',256,'behavior_R2','source_decoder','Pure F gain at256ms'),
            ('explicit_F_advantage_r2',256,'behavior_R2','source_decoder','F − direct at256ms')]
        fig,axes=plt.subplots(2,2,figsize=(10,8))
        for ax,(metric,horizon,normalization,probe,title) in zip(axes.flat,choices):
            rows=table[table.metric.eq(metric)&table.horizon_ms.eq(horizon)&
                table.normalization.eq(normalization)&table.probe.eq(probe)]
            session_curve(ax,rows,'value',x='history_ms');ax.set_title(title);ax.legend()
            ax.set_xticks([64,128,256,400]);ax.set_ylabel('Correlation' if metric=='latent_autocorrelation' else 'R² or R² difference')
        save(fig,root,'F7_history_length_effect.png',note='All 12 sessions, seed 0; 64/128/256 ms models retrained. 400 ms reuses the main seed-0 models. Session bootstrap 95% CI.')


if __name__=='__main__':
    main()
