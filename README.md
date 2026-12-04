# AER · 跨会话神经解码

本项目研究能否利用目标会话的短段无标签神经记录调整编码器，从而在新会话中解码二维运动速度。AER（Amortized Encoder Reparameterization）从神经上下文生成低秩参数调整。源码包含 Indy、Loco 和 DANDI reaching 实验，也包含后续的 VISEEG EEGNet、跨会话表征和情绪视频基线实验。

[2026-11-20 项目概述](PROJECT_OVERVIEW_FOR_CODEX.txt)记录了研究目标、实验结果和原服务器的迁移历史。其中的压缩包、检查点、数据目录和报告路径均指当时的完整工作区。本仓库提供实验源码、配置、测试和工具。

## 下载与运行

```bash
git clone https://github.com/Luise-Demo/AER.git
cd AER
```

主运动解码实验使用 Python 3.10。先在独立环境中安装适合服务器 GPU 的 PyTorch 构建，原环境使用 PyTorch 2.12.0+cu126。其余依赖版本见 [requirements.txt](requirements.txt)。在对应版本的 PyTorch 已安装后，可运行以下命令检查入口和模型。

```bash
python -m pip install -r requirements.txt
export WORK_PROJECT_PYTHON="$(command -v python)"
./run.sh -m src.body.trainers.train_reaching_baselines --help
./run.sh -m unittest discover -s tests -p 'test_reaching_phasec3_models.py'
```

## 从哪里开始

- [模型](src/body/models/) 和 [训练器](src/body/trainers/) 实现 reaching 解码、适配器拟合与上下文校正。[阶段配置](configs/reaching/)定义数据路径和训练设置。Phase C.3 所继承的历史 YAML 已随配置保存在此目录。
- [实验入口](src/scripts/)包含跨动物对照、DANDI 验证、Indy 适配诊断和 VISEEG 分析。[情绪视频基线](src/emotion_video_baselines/)和 [EEGNet AER](src/scripts/viseeg_eegnet_aer/)附有各自的运行说明。
- 将 O’Doherty/Sabes 会话放在 `data/raw/odoherty_sabes_reaching/`，DANDI 000688 的固定版本为 `0.250122.1735`，放在 `data/raw/dandi/000688/`。涉及历史检查点、试次划分或评分材料的流程，还需恢复对应的本地研究文件。部分历史队列脚本带有原服务器绝对路径，使用前应核对路径、输出目录与 GPU 配置。

## 可选外部基线

外部方法包装位于 [src/body/benchmarks/](src/body/benchmarks/)。复现相应基线时，将上游仓库检出到下表路径，并切换到对应提交。NoMAD 包装另使用独立 Python 环境 `.venvs/nomad_native/`。部分历史诊断还使用原环境的 `third_party/latent_validation/` 校验工具。

| 方法 | 相对目录 | 上游版本 |
| --- | --- | --- |
| NeuroBench | `third_party/neurobench` | [e521c28](https://github.com/NeuroBench/neurobench/tree/e521c28f5798cb40bb9423758bf066dad53fe070) |
| MPA | `third_party/mpa_aer_20261012` | [bcb7186](https://github.com/ERNIS-LAB/snn-mpa-intracortical-neural-decoding-icann/tree/bcb718680e96d73cfab799b2309234dca2bdfdbd) |
| NoMAD | `third_party/nomad_aer_20261012` | [aa3c8fa](https://github.com/snel-repo/nomad/tree/aa3c8faadf053d0b22160458854c076dcb13eb7e) |
