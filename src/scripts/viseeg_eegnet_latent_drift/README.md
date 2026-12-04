# EEGNet 分类头64维漂移分析

运行代号 `20261203_sub87737672_head64_drift`：2026-12-03 / 被试87737672 / 实际分类头64维 / 观测特征分布变化。仅推理，历史实验只读。配置 `configs/viseeg_eegnet_latent_drift/head64.json`，旧模型路径由 `outputs/viseeg_eegnet_aer/20261203_sub87737672_eegnet_aer/MODEL_LOCK.json` 锁定。

在项目根目录用既有mtenv：

```bash
cd '/home/liudemao/work project'
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR=/tmp/viseeg_mpl
./run.sh -m src.scripts.viseeg_eegnet_latent_drift.run export --device cpu
./run.sh -m src.scripts.viseeg_eegnet_latent_drift.run analyze
./run.sh -m src.scripts.viseeg_eegnet_latent_drift.run tsne
./run.sh -m src.scripts.viseeg_eegnet_latent_drift.run report
./run.sh -m src.scripts.viseeg_eegnet_latent_drift.run verify
```

导出完成有SHA封存，重跑export会校验并复用；t-SNE按配置已存在则复用。analyze重算固定随机种子的统计；report重算轻量补充诊断、画图和报告，不调用模型推理。verify独立核验矩阵乘法、原flatten顺序、UID/角色、归档预测、PCA参考、坐标、配对分数恒等式、共同平移正交分解、块抽样计划以及原文件哈希。输入依赖现有全部归档，不需要网络。新目录中的派生产物可复现覆盖，绝不写历史目录。

模块：export.py按真实Linear.forward_pre_hook提取，annotate仅在封存后读目标标签；analyze.py计算64维几何、PCA/t-SNE、块重抽、分半、模式控制和误判转移；supplement.py补充整日/空场表、三seed汇总、固定竞争类分数差及高影响试次诊断（无筛除）；plots.py同时输出PNG/PDF；report.py生成中文报告；verify.py完成审计。

逐试次表、8条件z/logits/probabilities、PCA全64坐标、重抽数组和JSON核验保存在 `outputs/viseeg_eegnet_latent_drift/20261203_sub87737672_head64_drift/`。报告与22组PNG/PDF在 `reports/viseeg_eegnet_latent_drift/20261203_sub87737672_head64_drift/`。先读REPORT.md的采样限制：同块匹配分半无法表示单样本块，最终场4/6个块仍然很少；不把源参考条件区间作为跨日期区间。
