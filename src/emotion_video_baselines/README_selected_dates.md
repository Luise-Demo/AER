# 指定三日与等量三日：固定训练方案的探索性比较

配置 `gru_selected3dates_vs_matched3dates`：GRU 门控循环单元；selected3dates 指定 2026-10-26、11-02、11-03；vs 表示比较；matched3dates 表示从 10-27、10-28、10-29 一次抽样匹配呈现数和类别数。运行 ID `20261124_gru_selected3dates_vs_matched3dates`。

新增设置 `A_first10s`、`A_fulltrial`、`B_first10s`、`B_fulltrial`。A=指定三日、B=等量三日；first10s=前 2000 点、fulltrial=完整序列。每项三个 seed、内部选轮数再全来源从头重训，共 24 次拟合、12 个新最终模型。C=原前三 session 的两种输入，复用既有最终预测。

日期是历史结果驱动的选择，因此本轮是探索性比较，不作独立确认；不据测试结果改日期、重抽 B、选 seed、改阈值或模型。

在项目根目录运行：

```bash
./run.sh -m src.emotion_video_baselines.selected_dates prepare
bash src/emotion_video_baselines/run_selected_dates.sh run
./run.sh -m src.emotion_video_baselines.selected_dates audit
./run.sh -m unittest discover -s tests/emotion_video_baselines -p test_selected_dates.py -v
```

GPU 1 默认运行，不影响 GPU 0 的其他任务。原环境和模型、训练函数只读复用。支持 `train`、`evaluate`、`analyze`、`audit` 分阶段；锁定后 prepare 只检查，不重抽。各 fit 保存最后 checkpoint、优化器、随机数状态及历史，已完成阶段不重训；全部 12 个最终 checkpoint 封存后再正式评估。

A/B 各 252 呈现，类别 87/83/82。B 配额采用精确整数最大余数法，日期早者打破余数平局；label=0/1/2、日期升序，候选 UID 字典序固定，单个 np.random.default_rng(20261124) 顺序无放回抽样；当前候选逻辑组均为单次呈现，代码验证后抽样，禁止拆组。每个来源按日期×类别在组级固定内部 201/51 分割，split_seed=20261124，两个输入和三个 seed 共用。

范围 1：A 的其余 11 日期，769 呈现，含更早日期。范围 2：五日共同未来，393 呈现/390 组，六方案比较。范围 3：去除共享 session 12 的 11-09 后，357 呈现/354 组，session 完全未见；同时删除一个日期，不将差异仅归因于 session。每范围的 UID、group 清单及来源/测试组交叉检查单独保存。

主比较固定为范围 2 的 fulltrial A−B。Macro-F1 固定三类、零分母=0；Balanced Accuracy 只平均出现的真实类别。单独三类召回无真实类别时 NA，正性精确率无正性预测时 NA；均值/样本 SD 和有效 seed 数明确保存。g=100×(预测负性比例−真实负性比例)，|g| 先逐 seed 求绝对值再平均。正性/负性误报率分母分别为真实非正性/非负性。

主区间：2000 次逻辑组配对 bootstrap，固定 seed=271828，两来源/三个 seed 共用组权重，每次重算真实比例、g 和 |g|，逐 seed 作差后平均。区间是条件于当前数据和固定模型的各指标单独区间，未校正历史日期选择。敏感性分析仅复用固定预测，含逐 seed、逐一剔除未来日期、357 子集和 first10s。

`overall_metrics.csv`、`per_date_metrics.csv` 的 `_mean`、`_std`、`_valid_seed_n` 分别为有效 seed 均值、ddof=1 SD、有效数量；比例存 0–1，g 和 |g| 已为百分点。`paired_differences_*` 的 delta 以 unit 列区分百分点和次数。`bootstrap_intervals.csv` 三项均为百分点。`predictions.csv` 按来源/输入/seed/UID 唯一；A 覆盖 769 呈现，B/C 覆盖 393，其他范围从这些固定预测取子集。

报告在 `reports/emotion_video_baselines/20261124_gru_selected3dates_vs_matched3dates/REPORT.md`，两张主要图及完整表同步保存。`COMPLETION_AUDIT.json` 检查旧文件未修改、锁定时序、24 次拟合、指标独立重算、NA/SD、重采样复核和 checkpoint 回放。
