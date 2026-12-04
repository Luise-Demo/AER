from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch


@dataclass
class EncoderOutput:
    """
    通用编码器输出。

    z:
        编码器主输出，一般是低维变量或高维表征。
    aux:
        附加信息，例如 z_pca、z_residual、flattened input 等。
    """
    z: torch.Tensor
    aux: Dict[str, Any] = field(default_factory=dict)

@dataclass
class DynamicsOutput:
    """
    动力学模块统一输出。

    drift:
        f(z)，即确定性漂移项。
    diffusion:
        sigma(z)，通常 shape=[B, d, d]。
    potential:
        V(z)，shape=[B] 或 [B, 1]。
    grad_potential:
        ∇V(z)，shape=[B, d]。
    aux:
        其他中间量，例如 M, W, cov 等。
    """
    drift: torch.Tensor
    diffusion: torch.Tensor
    potential: Optional[torch.Tensor] = None
    grad_potential: Optional[torch.Tensor] = None
    aux: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LossOutput:
    """
    通用损失输出。

    loss:
        用于反向传播的总损失。
    components:
        各个子损失，用于日志记录。
    aux:
        其他辅助信息，例如预测值、中间变量等。
    """
    loss: torch.Tensor
    components: Dict[str, torch.Tensor] = field(default_factory=dict)
    aux: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelOutput:
    """
    通用模型输出。

    logits:
        分类模型输出，可选。
    z:
        低维坐标或潜在表征，可选。
    recon:
        重建结果，可选。
    aux:
        其他中间信息。
    """
    logits: Optional[torch.Tensor] = None
    z: Optional[torch.Tensor] = None
    recon: Optional[torch.Tensor] = None
    aux: Dict[str, Any] = field(default_factory=dict)