"""Independently check locked endpoint plans and describe every registered condition."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(part, key):
    if key in ('Frozen', 'Moments'):
        return [part, key, '两个来源共用同种子底座', '底座基线',
                '使用源底座矩' if key == 'Frozen' else '使用当前前缀矩', '无条件生成器', '无', '无代码']
    names = key.split('.')
    if part == 'A':
        model, gate, code = names
        source = '原折内六源会话'
        scale, raw = '源底座尺度', '保留 194 维'
    else:
        n, model, gate, code = names
        source = {'n1': '仅首日', 'n6': '最早六日'}[n]
        scale = '参考与上下文各自校正' if 'self' in model else '首日底座尺度'
        raw = '保留 194 维' if 'raw' in model else '生成头 194 维置零'
        if code == 'static':
            scale, raw = '无条件生成器', '无'
    learned = 'joint' in model or model == 'six_context_full'
    gate_name = ('原生学习 α' if gate == 'native' else
                 '推理强制 α=1' if learned else '训练与推理固定 α=1')
    codes = {'day': '当天前 60 秒生成', 'zero': '11 维全零',
             'mean': '本检查点获准源前缀的会话等权平均', 'wrong': '上一个不同测试日首会话，首测试日用首日源',
             'static': '独立优化共享代码和算子基'}
    return [part, key, source, model, gate_name, scale, raw, codes[code]]


def main(run_id):
    name = 'indy_context_calibration_' + run_id
    out, report = ROOT / 'outputs/reaching' / name, ROOT / 'reports' / name
    locked = load(out / 'protocol_lock.json')
    for path, expected in locked['files'].items():
        assert sha(ROOT / path) == expected, path
    config = load(out / 'config.json')
    sources = config['sources']
    with (out / 'expected_predictions.csv').open() as f:
        expected = list(csv.DictReader(f))
    assert len({tuple(row.values()) for row in expected}) == 5319
    dictionary = [describe(part, key) for part, field in [('A', 'akeys'), ('B', 'bkeys')] for key in config[field]]
    assert {(r[0], r[1]) for r in dictionary} == {(r['part'], r['condition']) for r in expected}
    with (report / 'condition_dictionary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['部分','完整条件键','来源','模型','解码门控','q_x 与 q_z 尺度','生成头显式原始矩差','代码或权重'])
        writer.writerows(dictionary)
    plans = load(out / 'B/plans/steps.json')
    summaries = []
    for s in config['seeds']:
        order = np.array(plans[str(s)]['slot_order'])
        assert len(order) == 1000
        for start in range(0, len(order), 24):
            epoch = order[start:start+24]
            assert len(np.unique(epoch)) == len(epoch) and np.all((epoch >= 0) & (epoch < 24))
        freq = np.bincount(order, minlength=24)
        assert sorted(set(freq.tolist())) == [41,42] and np.count_nonzero(freq == 42) == 16
        for n in (1,6):
            allocations = np.zeros(n, dtype=int)
            indices = set()
            for j in range(24):
                ordinal = 0 if n == 1 else (j // 6 + j % 6) % 6
                with np.load(out / f'B/plans/n{n}_slot{j:02}.npz') as f:
                    relative = np.arange(192)*20 + 180600 + 5000*j
                    np.testing.assert_array_equal(f['relative_ms'], relative)
                    np.testing.assert_allclose(np.diff(f['endpoints_s']), .02, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(np.diff(f['neural_support_s'], axis=1), .424, atol=1e-12, rtol=0)
                    lo, hi = f['allowed_s']
                    for support in ('neural_support_s','behavior_support_s'):
                        assert np.all(f[support][:,0] >= lo) and np.all(f[support][:,1] < hi)
                    assert np.all(np.diff(f['position_indices']) > 0)
                    indices.update((sources[ordinal], int(ms)) for ms in relative)
                    allocations[ordinal] += len(relative)*freq[j]
            assert len(indices) == 4608 and allocations.sum() == 192000
            summaries.append(dict(seed=s, source_days=n, unique_endpoints=len(indices),
                                  scheduled_exposures_by_session=dict(zip(sources[:n], allocations.tolist()))))
    result = dict(protocol_sha256=sha(out/'protocol_lock.json'), verifier_sha256=sha(Path(__file__)),
                  status='passed', locked_files=len(locked['files']), conditions=len(dictionary),
                  A_expected=sum(r['part']=='A' for r in expected), B_expected=sum(r['part']=='B' for r in expected),
                  per_seed_plans=summaries, scope='locked metadata and schedules only')
    (report / 'registration_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f"verified {result['locked_files']} locked files, {len(dictionary)} conditions, {len(expected)} expected sequences")


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id', default='20261125')
    main(parser.parse_args().run_id)
