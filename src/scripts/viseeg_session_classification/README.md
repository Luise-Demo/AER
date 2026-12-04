# VISEEG sub-87737672 分类实验

独立模块；不修改已有 Indy 或 Emotion Video 模型的默认行为。

配置 `configs/viseeg_session_classification/sub87737672_g5_teacher.json` 对应一次完整固定方案。完整权限、预算及解释边界见 `reports/viseeg_session_classification/20261201_sub87737672_g5_teacher/PLAN.md`。

在项目根目录运行（`./run.sh` 固定项目 Python 环境）：

```bash
./run.sh -m src.scripts.viseeg_session_classification.run prepare
./run.sh -m src.scripts.viseeg_session_classification.run smoke --device cuda:0
./run.sh -m src.scripts.viseeg_session_classification.run lock
./run.sh -m src.scripts.viseeg_session_classification.run train --device cuda:0
./run.sh -m src.scripts.viseeg_session_classification.run blind --device cuda:0
./run.sh -m src.scripts.viseeg_session_classification.run score
./run.sh -m src.scripts.viseeg_session_classification.run report
./run.sh -m src.scripts.viseeg_session_classification.run verify
./run.sh -m unittest src.scripts.viseeg_session_classification.test_contract
./run.sh -m src.scripts.viseeg_session_classification.finalize
```

默认线程数2；GPU进程设置显存份额上限10%。CPU亦可运行。训练不访问目标条件或 EEG；盲预测单独进程读取匿名全部条件 EEG，文件访问审计拒绝原始包和标签目录。三个任务、六条件和三个seed全部预测后才写 `BLIND_SEAL.json`，评分入口验证其所有SHA256。标签条件和历史EEGNet仅此后读取。该封存保证本轮流程隔离；用户给出的历史公开成绩不是重新获得的盲数据。

完成阶段校验哈希后复用；未完成阶段每20步（教师10步）保存模型、优化器、完整已提交日志并恢复。批次计划事前固定；无随机网络层。`executed_updates.jsonl`保留实际尝试及可能回滚重复计算，`computation_budget.csv`区分有效与实际曝光。没有使用测试成绩选择checkpoint或λ的入口。

输出树：

- `source/`：源日EEG、只含F/L/S/eligible validation的训练表、F归一化。
- `source_permissions.csv`、`prefix_manifest.csv`：原身份、分段和资格；`excluded_queries.csv`：剔除原因。
- `teacher_eligibility.csv`：每类F/L/S计数及教师资格。
- `training/<task>/seed*/`：公共GRU、G5、两初始化教师、两λ学生、E同一轨迹；选择回执、梯度/冻结审计和batch计划。
- `blind_input/`：匿名索引、EEG、公共物理参考前缀及冻结F统计。
- `MODEL_LOCK.json`、`PREDICTION_LOCK.json`、`BLIND_SEAL.json`：模型、推理/评分实现与输入、全部盲预测校验。
- `private/`：仅评分端可读的原UID/日期/session关联。
- `blind_predictions/`：所有条件后缀的三个分类器logits/概率，访问和零码审计。
- `scoring/`：原UID关联后任务预测、逐seed/日/session/总体指标、配对差、混淆矩阵、类别贡献、曝光记账。
- `COMPLETION_AUDIT.json`：独立重算、checkpoint冻结及CPU预测回放结果。

评分单位为发布trial UID；不存在跨trial的时间点/窗口独立抽样。逐场缺类时BA/Macro-F1为NA，trial保留日内合并评分。主结果=两个目标日期的BA等权均值；另外提供目标全部trial池化指标。种子SD仅为训练随机性，无跨日期显著性或置信区间主张。
