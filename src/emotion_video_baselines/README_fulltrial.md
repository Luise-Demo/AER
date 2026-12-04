# `gru_first3_sessions_fulltrial` 配对实验

`gru`：单层单向门控循环单元，hidden_size=64；`first3_sessions`：最早三个 session 提供训练/内部验证；`fulltrial`：训练、验证、测试全部使用完整采样序列。运行 ID 为 `20261124_gru_first3_sessions_fulltrial`。

唯一 first10s 对照是 `outputs/emotion_video_baselines/20261124_gru_first3_sessions`。原 split_manifest.csv 逐字节复制并哈希检查，无重划分；前三个 session 163 次呈现，130/33 内部划分；后续 858 次测试呈现，855 个逻辑组、12 日期、287 个真实正性。来源与测试均含 2026-10-26，非严格日期互斥。

在项目根目录运行：

```bash
./run.sh -m src.emotion_video_baselines.fulltrial prepare
bash src/emotion_video_baselines/run_fulltrial.sh run
./run.sh -m src.emotion_video_baselines.fulltrial audit
./run.sh -m unittest discover -s tests/emotion_video_baselines -p test_fulltrial.py -v
```

GPU 0 默认运行；可分别执行 `train`、`evaluate`、`analyze`、`audit`。`prepare` 先审计旧预测/训练日志/样本覆盖，再生成全序列 float32 微伏/100 的时间×通道缓存并验证每个前 2000 点与旧缓存严格相等。`train` 只载入来源样本，依次 smoke、三个 seed 内部选轮数、三个 seed 重新初始化后的全部来源重训。所有最终模型哈希封存后 `evaluate` 才载入测试输入；独立 argmax，不做集成。阶段 checkpoint 包含优化器、随机数状态与日志，可以断点续跑；已完成阶段跳过。

输入通过批内补齐形成张量，但单向 GRU 的有效前缀不受未来补齐影响；真实长度掩码使时间均值及 loss 梯度不包含补齐点。所有有效时间点参与反向传播，每次呈现等权交叉熵，不截断、不降采样、不长度分桶。固定概率容差 1e-5，补齐输入梯度必须严格为零。

`fulltrial_report.py` 用 outer join 验证 `(trial_uid, seed)` 一一对应；所有指标逐 seed 计算后求均值与样本 SD。Δ 为逐 seed 的 fulltrial−first10s。独立正性召回/精确率的零分母为 NA，主 Macro-F1 固定三类零分母=0，Balanced Accuracy 只平均出现的真实类别。NA 仅在共同有效 seed 上做差，并输出有效数。2000 次 bootstrap 按 855 逻辑组共享重采样权重，保存权重与原始分布；条件于当前测试数据及固定模型对。

`overall_metrics.csv`、`per_date_metrics.csv`、`per_session_metrics.csv` 为宽表：`first10s_`/`fulltrial_`/`delta_` + 指标名 + `_mean`/`_std`/`_valid_seed_n`。`per_seed_metrics.csv` 是逐 seed、条件、范围的表。比例以 0–1 保存；bootstrap_intervals.csv 另含 `_pp` 百分点列。`paired_predictions.csv` 保存三类概率、身份、长度和正性变化标记。每日均先合并当天呈现再重算指标；不平均 session 指标。三 seed 的计数均值是模型间平均次数，不是额外独立样本。

输出与中文报告在同名独立 outputs/reports 目录。`COMPLETION_AUDIT.json` 核查旧文件未修改、六次拟合、固定划分、指标独立重算、组 bootstrap 抽样回放与测试访问顺序。任何工程修复保存在 engineering_logs/，与正式失败区分；不得用测试结果选择配置或 seed。
