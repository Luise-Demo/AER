"""Completion requires all experiments, intact artifacts, and the actual final report."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import pandas as pd
from PIL import Image
from src.body.data.reaching_phasec import digest,read_json,write_json
from src.body.data.reaching_phasec3 import configuration,panel
from src.body.data.reaching_phasec3_cross import verify_lock
from src.body.trainers.reaching_phasec3 import fit_path,now
from src.scripts.run_reaching_phasec3_cross import case_grid
from src.scripts.run_reaching_phasec3_parallel_sources import verify_completed

TABLES=['encoder_parameter_match.csv','encoder_source_performance.csv','latent_autocorrelation.csv',
    'latent_increment_psd.csv','latent_linear_predictability.csv','latent_history_sufficiency.csv',
    'explicitF_transition_diagnostics.csv','explicitF_pure_gain.csv','explicitF_vs_direct_future.csv',
    'teacher_latent_ceiling.csv','transition_residual_structure.csv','history_length_sensitivity.csv',
    'common_AER_cross_session.csv','native_AER_cross_session.csv','cross_session_F_results.csv',
    'WINDOW_OVERLAP_AUDIT.csv','GRU_TCN_PARAMETER_MATCH.csv','source_parameter_counts.csv']
FIGURES=['G1_GRU_state_semantics.png','G2_GRU_vs_TCN_current.png','G3_latent_autocorrelation_by_encoder.png',
    'G4_nonoverlap_latent_predictability.png','G5_history_sufficiency_gain.png','F1_PureFGain_GRU_vs_TCN.png',
    'F2_StepRatio_GRU_vs_TCN.png','F3_transition_cosine_GRU_vs_TCN.png',
    'F4_explicitF_vs_direct_future_by_encoder.png','F5_teacher_gap_by_encoder.png',
    'F6_residual_ACF_by_encoder.png','F7_history_length_effect.png','F8_encoder_F_interaction_summary.png']
REPORT='PHASEC3_GRU_RECURRENCE_AND_EXPLICIT_F_REPORT.md'


def verify_current_review_with_snapshot(root: Path) -> None:
    """The current-stage G2 was preserved before the later factorial redraw."""
    path=root/'CURRENT_LATENT_REVIEW_LOCK.json';record=read_json(path)
    assert record['status']=='reviewed_and_locked'
    live=str((root/'figures'/'G2_GRU_vs_TCN_current.png').resolve())
    snapshot=str((root/'review_snapshots'/'G2_current_stage_snapshot.png').resolve())
    assert live in record['artifact_hashes'] and snapshot in record['artifact_hashes']
    assert record['artifact_hashes'][live]==record['artifact_hashes'][snapshot]
    assert digest(Path(snapshot))==record['artifact_hashes'][snapshot]
    for name,expected in record['artifact_hashes'].items():
        if name!=live:
            assert digest(Path(name))==expected,f'Changed current-stage artifact:{name}'


def report_structure(text: str) -> dict:
    sections=[int(value) for value in re.findall(r'^##\s+(\d+)\.',text,flags=re.MULTILINE)]
    answers=[int(value) for value in re.findall(r'^###\s+Q(\d{2})\b',text,flags=re.MULTILINE)]
    if sections!=list(range(1,15)) or sorted(answers)!=list(range(1,41)):
        raise ValueError('Final report requires14ordered sections and40direct Q01..Q40 answers')
    if re.search(r'\b(?:TODO|PLACEHOLDER)\b',text):
        raise ValueError('Unfinished placeholder in final report')
    return dict(numbered_sections=14,direct_answers=40)


def legacy_baseline(root: Path) -> None:
    destination=root/'LEGACY_PRESERVATION_BASELINE.json'
    if destination.exists():
        verify_lock(destination,'locked');return
    original=root.parent/'phaseC2_aer'
    paths=[original/'PHASEC2_PROVENANCE_AUDIT.json',original/'PHASEC2_FINAL_MODEL_LOCK.json',
        original/'PHASEC2_M3_M6_AND_AER_REPORT.md']
    paths+=list(original.glob('*access*.jsonl'))
    hashes={str(path.resolve()):digest(path) for path in paths}
    for manifest in paths[:2]:
        record=read_json(manifest)
        for path,expected in record.get('artifact_hashes',{}).items():
            assert digest(Path(path))==expected,f'Legacy artifact changed before baseline:{path}'
            hashes[path]=expected
    write_json(destination,dict(status='locked',at=now(),artifact_hashes=hashes,
        old_directory_written=False,scope='C2final_model_lock/provenance/report_and_root_access_logs'))


def audit(root: Path,config: dict) -> dict:
    hashes={};table_rows={};fit_count=0;gpu_devices=set()
    for name in TABLES:
        path=root/name;table=pd.read_csv(path);assert not table.empty,name
        table_rows[name]=len(table);hashes[str(path)]=digest(path)
    for name in FIGURES:
        path=root/'figures'/name
        with Image.open(path) as picture:
            assert picture.width>=1000 and picture.height>=500;picture.verify()
        hashes[str(path)]=digest(path)
    verify_current_review_with_snapshot(root)
    hashes[str(root/'CURRENT_LATENT_REVIEW_LOCK.json')]=digest(root/'CURRENT_LATENT_REVIEW_LOCK.json')
    for name,status in [('SEMANTICS_CPU_VERIFICATION.json','passed'),
        ('PANEL_DATA_VERIFICATION.json','passed'),('LEGACY_PRESERVATION_BASELINE.json','locked'),
        ('MAIN_FACTORIAL_REVIEW_LOCK.json','reviewed_and_locked'),
        ('MECHANISM_REVIEW_LOCK.json','reviewed_and_locked'),('HISTORY_EXTRACTION_COMPLETE.json','completed'),
        ('HISTORY_ANALYSIS_COMPLETE.json','completed'),('cross_session/CROSS_ANALYSIS_COMPLETE.json','completed')]:
        path=root/name;verify_lock(path,status);hashes[str(path)]=digest(path)
    semantics=read_json(root/'gru_hidden_state_numerical_audit.json')
    assert semantics['status']=='passed' and len(semantics['cases'])==12
    assert read_json(root/'CANONICAL_BUNDLE_VERIFICATION.json')['status']=='passed'
    for history in (64,128,256,400):
        for session in panel(config):
            for encoder in ('GRU','TCN'):
                for family in ('C','D','F'):
                    for seed in ((0,1,2) if history==400 else (0,)):
                        directory=fit_path(root,session,encoder,family,seed,history)
                        report=verify_completed(directory);assert report is not None
                        assert report['cuda_visible_devices'] and report['device_name']=='NVIDIA RTX A6000'
                        gpu_devices.add(report['cuda_visible_devices']);fit_count+=1
                        verify_lock(directory/'extracted'/'EXTRACTION_COMPLETE.json','completed')
                        hashes[str(directory/'FIT_COMPLETE.json')]=digest(directory/'FIT_COMPLETE.json')
    assert fit_count==432
    for family in ('C','D','F'):
        verify_lock(root/f'SOURCE_{family}_ANALYSIS_COMPLETE.json','completed')
    cross_count=0;context_count=0
    for kind in ('common','native'):
        cross=root/'cross_session';verify_lock(cross/f'{kind.upper()}_CROSS_MODELS_LOCK.json','locked')
        verify_lock(cross/f'{kind.upper()}_CROSS_EVALUATION_COMPLETE.json','completed')
        gate=verify_lock(cross/f'{kind.upper()}_CONTEXT_GATE.json','locked')
        for fold,encoder,family,_,seed in case_grid(kind):
            directory=cross/fold/f'{encoder}_{family}_{kind}'/f'seed{seed}'
            for prefix in (directory/'current_adapter',directory/'future'/'shared'):
                item=read_json(prefix/'FIT_COMPLETE.json');assert item['status']=='completed'
                assert item['checkpoint_sha256']==digest(prefix/'best_checkpoint.pt')
            if gate['eligible'][encoder]:
                context=directory/'future'/'context';item=read_json(context/'FIT_COMPLETE.json')
                assert item['checkpoint_sha256']==digest(context/'best_checkpoint.pt');context_count+=1
            verify_lock(directory/'evaluation'/'EVALUATION_COMPLETE.json','completed');cross_count+=1
    assert cross_count==72
    structure=report_structure((root/REPORT).read_text())
    for name in (REPORT,'GRU_STATE_SEMANTICS_AUDIT.md','gru_hidden_state_numerical_audit.json',
        'encoder_F_interaction_statistics.json'):
        hashes[str(root/name)]=digest(root/name)
    figure_review=verify_lock(root/'FINAL_FIGURE_REVIEW.json','reviewed')
    assert set(figure_review['figures_reviewed'])==set(FIGURES)
    return dict(status='passed',at=now(),source_fits=432,main_fits=216,additional_history_fits=216,
        cross_current_models=72,cross_shared_future_models=72,conditional_context_models=context_count,
        required_figures=13,report=structure,table_rows=table_rows,artifact_hashes=hashes,
        source_gpu_uuids=sorted(gpu_devices),scientific_claims_require_reading_final_report=True,
        unit='session',independent_animals=1,old_C2_artifacts_unchanged=True,
        current_stage_G2_verified_from_preserved_snapshot=True)


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--record-legacy-baseline',action='store_true')
    args=parser.parse_args();config,root=configuration()
    if args.record_legacy_baseline:
        legacy_baseline(root);return
    result=audit(root,config);write_json(root/'PHASEC3_FINAL_COMPLETION_AUDIT.json',result)
    print('C.3 required experiments, artifacts and final report verified.',flush=True)


if __name__=='__main__':
    main()
