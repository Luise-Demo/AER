"""Descriptive views of already registered external accuracy/cost measurements."""
from pathlib import Path
import csv
import json
import numpy as np

from src.body.data.reaching_aer_benchmark.contracts import write_json


def render(root: Path):
    costs = json.loads((root/'tables/target_cost_records.json').read_text())
    stats = json.loads((root/'tables/external_statistics.json').read_text())['descriptive']
    cohort = {r['session'] for r in json.loads((root/'manifests/data_qc.json').read_text())
              if r['eligible'] and r['animal'] == 'indy'}
    expected = {(sid, seed) for sid in cohort for seed in (0, 1, 2)}
    methods = ('gru', 'aer', 'snn', 'mpa', 'lfads', 'nomad')
    summary = []
    for budget in ('single_source', 'multisource'):
        for method in methods:
            adaptive = method in ('aer', 'mpa', 'nomad')
            for seconds in ((30, 60) if adaptive else (0,)):
                rows = [r for r in costs if r['group'] == 'external' and r['version'] == 'unified'
                        and r['budget'] == budget and r['method'] == method
                        and r['context_seconds'] == seconds
                        and not r.get('identical_frozen_prediction_reused', False)]
                if len(rows) != len(expected) or {(r['session'], r['seed']) for r in rows} != expected:
                    raise AssertionError('Incomplete descriptive cost cohort: ' + str((budget, method, seconds)))
                accuracy = next(r for r in stats if r['version'] == 'unified' and r['budget'] == budget
                                and r['method'] == method and r['context_seconds'] == (seconds or 60))
                adaptation = [r['target_adaptation_compute_seconds'] for r in rows]
                def constant(key):
                    values = {r.get(key, 0) for r in rows}
                    if len(values) != 1:
                        raise AssertionError('Unexpected heterogeneous parameter/update count: ' + key)
                    return next(iter(values))
                summary.append(dict(budget=budget, method=method, context_seconds=seconds,
                    cost_records=len(rows), r2_mean=accuracy['mean'], r2_ci95=accuracy['ci95'],
                    adaptation_seconds_median=float(np.median(adaptation)),
                    adaptation_seconds_q25_q75=np.quantile(adaptation, [.25, .75]).tolist(),
                    batch1_ms_median=float(np.median([r['batch1_inference_s'] * 1000 for r in rows])),
                    target_gradient_steps=constant('target_gradient_steps'),
                    target_trainable_parameters=constant('target_trainable_parameters'),
                    shared_model_parameters=constant('shared_model_parameters'),
                    generated_code_dimensions=constant('generated_code_dimensions')))
    write_json(root/'tables/external_cost_tradeoffs.json', dict(scope='descriptive; unified D only', rows=summary,
        accuracy='registered session-equal seed-averaged R2 and existing date-cluster95% intervals',
        cost='median over all session/seed records; frozen30/60 copies deduplicated; no new inferential test',
        conditions='CPU,2 threads/worker,up to12 concurrent workers;resident batch1;no disk/transfer timing',
        adaptation='method-reported computation after neural context preparation; not end-to-end acquisition latency'))
    with (root/'tables/external_cost_tradeoffs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    import matplotlib.pyplot as plt
    colors = dict(zip(methods, ('#999999', '#0072b2', '#b2b2b2', '#d55e00', '#666666', '#009e73')))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, budget in zip(axes, ('single_source', 'multisource')):
        for row in summary:
            if row['budget'] != budget or row['context_seconds'] not in (0, 60) or row['r2_mean'] is None:
                continue
            x, y = row['batch1_ms_median'], row['r2_mean']
            color = colors[row['method']]
            if row['r2_ci95'] is not None:
                lo, hi = row['r2_ci95']
                ax.vlines(x, lo, hi, color=color, linewidth=1.3)
            ax.scatter(x, y, color=color, marker='o' if row['context_seconds'] else 's', s=38)
            ax.annotate(row['method'].upper(), (x, y), xytext=(5, 5), textcoords='offset points', fontsize=8)
        ax.set_xscale('log'); ax.axhline(0, color='black', linewidth=.6, linestyle='--')
        ax.set_title(budget.replace('_', ' ')); ax.set_xlabel('Resident batch=1 inference (ms; CPU median)')
        ax.set_ylabel('Session-equal mean R2 (existing 95% date-cluster CI)')
        ax.grid(alpha=.18)
    fig.suptitle('Unified external comparison: accuracy and measured CPU inference cost\n60s context for adaptive methods; no target context for frozen controls', fontsize=11)
    for suffix in ('png', 'pdf'):
        fig.savefig(root/'figures'/('external_accuracy_latency.'+suffix), dpi=180)
    plt.close(fig)
    lines = ['# 统一外部比较的精度与实测成本',
             '描述性汇总，保留全部Indy会话与三个seed。R²及CI直接引用既定统计；成本取逐会话/seed记录中位数。无适配预测的30/60秒重复副本只计一次。',
             'CPU每worker2线程、最多12个并发worker；batch1为resident输入，2次warmup后10次计时均值的跨记录中位数，不含磁盘或传输。适配耗时是各方法记录的神经context准备后的计算时间，不含采集30/60秒数据的等待，亦非完整部署延迟。',
             '|监督预算|方法|context秒|平均R²|适配计算中位秒|batch1中位ms|共享模型参数|目标更新参数|目标梯度步|生成代码维数|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        accuracy = '不可评分' if r['r2_mean'] is None else f"{r['r2_mean']:.4f}"
        lines.append(f"|{r['budget']}|{r['method']}|{r['context_seconds']}|{accuracy}|{r['adaptation_seconds_median']:.4f}|{r['batch1_ms_median']:.4f}|{r['shared_model_parameters']}|{r['target_trainable_parameters']}|{r['target_gradient_steps']}|{r['generated_code_dimensions']}|")
    lines += ['AER生成代码为11维，另有1维gate；目标更新参数为实际经梯度更新的参数。NoMAD共享参数、有效预测链参数与作者运行容器参数不同，详见参数清单及完整成本表。',
              '![精度与CPU推断成本](../figures/external_accuracy_latency.png)',
              '这是固定注册预算下的软件实测，不代表充分调参后的性能上限，也不能推出神经形态硬件能耗或完整系统实时能力。']
    (root/'report/COST_TRADEOFFS.md').write_text('\n\n'.join(lines)+'\n')
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('--root', required=True, type=Path)
    render(parser.parse_args().root)
