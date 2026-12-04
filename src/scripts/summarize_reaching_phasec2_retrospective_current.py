"""Apply the predeclared primary current families to the audited late sessions."""
from pathlib import Path
import pandas as pd
from src.body.data.reaching_phasec import read_json, write_json, digest
from src.body.evaluation.reaching_phasec1_probes import paired_stats, add_bh
from src.body.trainers.reaching_phasec1 import timestamp
from src.body.trainers.reaching_phasec1_basis import verify_hashes


def main() -> None:
    root = Path('outputs/reaching/phaseC2_aer').resolve()
    audit_path = root/'RETROSPECTIVE_INDEPENDENT_VERIFICATION.json'
    audit = read_json(audit_path)
    assert audit['status'] == 'passed'
    verify_hashes(audit['artifact_hashes'])
    path = root/'retrospective_old_metatest_session_summary.csv'
    table = pd.read_csv(path)
    table = table[table.horizon_ms.eq(0) & table.context_style.eq('first') & table.track.eq('main')]
    selection_path = root/'AER_SELECTION.json'
    selection = read_json(selection_path)
    selected = {s: selection['selected_arms'][s]['id'] for s in ('m3', 'm6')}
    e1 = {s: f'{s}_E1_r8_d6_o1' for s in ('m3', 'm6')}

    def select(method: str, seconds: int) -> pd.DataFrame:
        rows = table[table.method.eq(method)&table.context_seconds.eq(seconds)]
        assert len(rows) == 12 and rows.session_id.nunique() == 12
        assert rows.seed_count.eq(3).all() and set(rows.fold_id) == {'fold3'}
        return rows

    def compare(a: str, b: str, seconds: int) -> dict:
        result = paired_stats(select(a, seconds), select(b, seconds), samples=5000, seed=20260912)
        assert result['excluded_nonfinite'] == 0
        return dict(result, method_a=a, method_b=b, context_seconds=seconds, horizon_ms=0,
            inference_scope='within_Indy_previously_exposed_retrospective_nonconfirmatory',
            practical_equivalence_95ci_inside_001=result['ci_low'] > -.01 and result['ci_high'] < .01)

    families = dict(representation=[compare(a,b,seconds) for a,b in
        [(e1['m6'],e1['m3']),(selected['m6'],selected['m3'])] for seconds in (30,60)],
        AER=[compare(selected[s],e1[s],seconds) for s in ('m3','m6') for seconds in (30,60)])
    for name, records in families.items():
        add_bh(records)
        for row in records:
            row.update(BH_family=name, planned_BH_family_size=4)
    output = root/'RETROSPECTIVE_CURRENT_STATISTICS.json'
    paths = [path,audit_path,selection_path,root/'PHASEC2_STATISTICAL_PROTOCOL.md',Path(__file__).resolve()]
    write_json(output,dict(status='passed',at=timestamp(),families=families,
        artifact_hashes={str(p):digest(p) for p in paths}, previously_exposed=True,confirmatory=False,
        model_selection=False,neural_forward=False,secondary_24_budget_reported_descriptively=True))
    for name, records in families.items():
        for row in records:
            print(name, {key:row[key] for key in ['method_a','method_b','context_seconds','mean_delta',
                'median_delta','ci_low','ci_high','wilcoxon_p','bh_q','fraction_improved']},flush=True)


if __name__ == '__main__':
    main()
