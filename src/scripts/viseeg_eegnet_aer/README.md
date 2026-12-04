# VISEEG EEGNet 输入与逐点卷积 AER

运行配置 `configs/viseeg_eegnet_aer/position5_primary.json`。只使用 primary_role，不继承旧 GRU 的 F/L/S；历史 EEGNet seed42为所有AER公共底座。

项目根目录可复现命令（GPU需可用）：

```bash
./run.sh -m src.scripts.viseeg_eegnet_aer.run prepare
./run.sh -m src.scripts.viseeg_eegnet_aer.run smoke --device cuda:0
./run.sh -m src.scripts.viseeg_eegnet_aer.run lock
./run.sh -m src.scripts.viseeg_eegnet_aer.run train --device cuda:0
./run.sh -m src.scripts.viseeg_eegnet_aer.run blind --device cuda:0
./run.sh -m src.scripts.viseeg_eegnet_aer.run score
MPLCONFIGDIR=/tmp/viseeg_eegnet_mpl ./run.sh -m src.scripts.viseeg_eegnet_aer.run report
./run.sh -m src.scripts.viseeg_eegnet_aer.run verify
./run.sh -m src.scripts.viseeg_eegnet_aer.finalize
```

完成的训练阶段复用；未完成适配器每20步恢复模型/优化器，批次计划固定、无随机层。普通EEGNet每epoch恢复完整优化器、CPU/CUDA RNG和固定epoch采样计划。stepN.pt始终包含对应时刻优化器，阶段二从父选定step复制，不从末步取优化器。全部历史、发布包和旧实验保留。固定文件校验不符时停止，不静默覆盖。

输出路径：`outputs/viseeg_eegnet_aer/20261203_sub87737672_eegnet_aer`；报告路径：`reports/viseeg_eegnet_aer/20261203_sub87737672_eegnet_aer`。

- specification：用户主体规格、补充条款、session划分、配置快照；PLAN及TRAINING_LOCK：训练前合并方案与校验。
- source/permissions.csv：本轮trial权限；prefix_manifest.csv：前缀；matched_454.csv：固定等量子集；candidate_counts.csv：历史已见/新增UID与并集。
- prefix_permissions_corrected.csv：历史位置底座监督标记的权威更正版；原prefix_manifest该审计字段表示全条件源train，误标了34个非位置前缀，详见METADATA_CORRECTION.json。该字段未参与任何训练、选择或预测，锁定原件保留。
- training：21条实际训练轨迹、全部20步验证节点及优化器、Expanded每epoch日志/最优/恢复点、初始化/分叉审计与批次计划。
- MODEL_LOCK：全部选择固定；blind：匿名EEG和路由；blind_predictions：所有后缀预测（不预筛条件）、码和访问审计；BLIND_SEAL：预测SHA256。
- scoring：逐UID评分关联、概率、逐seed/场/日期指标、混淆矩阵、配对差、曝光和参数统计。
- COMPLETION_AUDIT：底座/BN、所选时刻优化器、UID权限、配对batch、指标复算及CPU回放。

本轮最终日期已在历史实验中公开。这里的盲流程是程序执行权限隔离，不声称测试日从未被研究者见过。固定Frozen/Moments仅一个值，复制三份不是独立seed。适配器seed不代表底座、被试或日期重复。
