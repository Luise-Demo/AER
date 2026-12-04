# GRU：最早三个 session 训练、全部后续 session 测试

配置：`configs/emotion_video_baselines/gru_first3_sessions.json`。
输出：`outputs/emotion_video_baselines/20261124_gru_first3_sessions/`。
报告：`reports/emotion_video_baselines/20261124_gru_first3_sessions/REPORT.md`。

本协议新增独立入口，不改动原 `20261124_first10s` 的配置、输出和训练代码。复用其分组、GRU 类、随机状态/保存工具、评分函数和经 SHA256 验证的固定幅值缓存。准备阶段先保存新 split，再访问并逐值核对已有缓存；缓存不含任何拟合的变换。

```bash
cd '/home/liudemao/work project'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/emotion_first3_mpl ./run.sh -m unittest tests.emotion_video_baselines.test_first_three tests.emotion_video_baselines.test_first_three_metrics -v
# 新运行首次准备；不要在活动训练或完成的实验中修改配置并重新 prepare。
./run.sh -m src.emotion_video_baselines.first_three_sessions prepare
# 先确认 GPU0 空闲，再放入持久 tmux。
tmux new-session -d -s emotion_gru_first3 -c '/home/liudemao/work project' 'bash src/emotion_video_baselines/run_first_three_sessions.sh run'
```

重启同一 `run` 命令可恢复：已完成 selection/final 阶段跳过，未完成阶段从各自 last.pt 恢复优化器、epoch 和全部 RNG 状态。stage/controller 锁防止同输出目录并发写入。想改变配置或训练代码时应使用新的 run_id/output/report 目录，不能解除现有实现锁。

也可分阶段运行 `train`、`evaluate`、`analyze`、`audit`。`train` 完成全部 3 个内部选择和 3 个从头重训，并保存 training_seal.json；`evaluate` 要求全部 final checkpoint 的哈希与封存一致。`analyze` 只基于已有预测重建表、图、报告与指标审计，不重训。最初测试推理和 checkpoint 回放需要 GPU；后续统计可用 CPU。

```bash
./run.sh -m src.emotion_video_baselines.first_three_sessions analyze
./run.sh -m src.emotion_video_baselines.first_three_sessions audit
```

本轮排序为 sessions 1/2/3 来源、4–19 测试：163 来源呈现（内部 130/33）与 858 测试呈现。来源/测试同含 2026-10-26，不能称严格日期互斥。分组无跨侧重叠，剔除清单为空。seed 0/1/2 选择 37/43/36 epochs，分别重新初始化，用全部 163 次呈现重训。

CSV 数值为比例而非百分数，列后缀 `_mean`/`_std` 表示 seed 均值/样本 SD。主整体结果先合并全部预测计算；`equal_date_metrics.csv` 是另外的等权日均。每日组数按子集计数，跨日期重复组可能在多个日表出现。

`per_date_metrics.csv` 和 `per_session_metrics.csv` 包含主指标及每类 precision/recall/F1 的均值、SD、n、组数、类别计数、覆盖和缺类/小样本标记；对应 `*_seed_metrics.csv` 是逐 seed 结果。`confusion_matrices.csv` 包含整体、日期和 session 的逐 seed 三类计数，另有按 scope 拆分与 seed 均值表。Dummy 确定性拟合一次，SD 为空。

模型训练 6/6 完成；3,432 行预测（3 个 GRU + 1 个 Dummy）覆盖全部测试呈现。全部 raw/cache 切片、固定划分、116 行独立 sklearn 指标、逐日期合并、最终 checkpoint 不同 batch-size 回放及测试访问顺序均通过。早期控制台序列化错误及修复记录保留，正式训练没有失败。完整范围、限制及数值见中文报告。
