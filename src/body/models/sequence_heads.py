from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttentionPooler(nn.Module):
    """
    对时间序列做可学习 attention pooling。

    输入:
        h_seq: [B, L, H]

    输出:
        h_pool: [B, H]
        attn:   [B, L]
    """

    def __init__(self, hidden_dim: int):
        super().__init__()

        self.score_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        h_seq: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if h_seq.ndim != 3:
            raise ValueError(f"Expected h_seq [B, L, H], got {tuple(h_seq.shape)}")

        score = self.score_net(h_seq).squeeze(-1)  # [B, L]
        if valid_mask is not None:
            valid_mask = valid_mask.to(device=h_seq.device, dtype=torch.bool)
            if valid_mask.shape != score.shape:
                raise ValueError(
                    f"Expected valid_mask shape {tuple(score.shape)}, got {tuple(valid_mask.shape)}"
                )
            if torch.any(valid_mask.sum(dim=1) == 0):
                raise ValueError("Each sequence needs at least one valid pooling token.")
            score = score.masked_fill(~valid_mask, float("-inf"))
        attn = torch.softmax(score, dim=-1)        # [B, L]
        h_pool = torch.sum(h_seq * attn.unsqueeze(-1), dim=1)

        return h_pool, attn


class GRUAttentionSequenceClassifier(nn.Module):
    """
    使用完整 z_seq 的序列分类器。

    核心思想：
        1. 不再直接 mean pooling；
        2. 可选拼接一阶差分 dz_t；
        3. 用 GRU 建模时间顺序；
        4. 用 attention pool 自动关注关键时间段；
        5. 输出 task group logits。

    输入:
        z_seq: [B, L, d]

    输出:
        {
            "logits": [B, num_classes],
            "h_seq": [B, L, H],
            "h_pool": [B, H],
            "attention": [B, L],
        }
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 96,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.1,
        use_delta: bool = True,
        mlp_hidden_dim: int = 64,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.dropout = float(dropout)
        self.use_delta = bool(use_delta)

        rnn_input_dim = self.input_dim * 2 if self.use_delta else self.input_dim

        self.input_norm = nn.LayerNorm(rnn_input_dim)

        self.gru = nn.GRU(
            input_size=rnn_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        rnn_out_dim = hidden_dim * (2 if bidirectional else 1)

        self.attn_pool = TemporalAttentionPooler(rnn_out_dim)

        self.classifier = nn.Sequential(
            nn.LayerNorm(rnn_out_dim),
            nn.Linear(rnn_out_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, num_classes),
        )

    def _augment_delta(self, z_seq: torch.Tensor) -> torch.Tensor:
        dz = torch.zeros_like(z_seq)
        dz[:, 1:, :] = z_seq[:, 1:, :] - z_seq[:, :-1, :]
        return torch.cat([z_seq, dz], dim=-1)

    def forward(self, z_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        if z_seq.ndim != 3:
            raise ValueError(f"Expected z_seq [B, L, d], got {tuple(z_seq.shape)}")

        if z_seq.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, got {z_seq.shape[-1]}"
            )

        if self.use_delta:
            x = self._augment_delta(z_seq)
        else:
            x = z_seq

        x = self.input_norm(x)

        h_seq, _ = self.gru(x)
        h_pool, attn = self.attn_pool(h_seq)

        logits = self.classifier(h_pool)

        return {
            "logits": logits,
            "h_seq": h_seq,
            "h_pool": h_pool,
            "attention": attn,
        }


class AttentionSequenceClassifier(nn.Module):
    """
    Direct attention-pooling classifier for z_seq.

    This head skips recurrent sequence re-encoding. It is useful as an
    ablation for Transformer encoders, where temporal interactions have
    already been modeled before producing z_seq.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 96,
        dropout: float = 0.1,
        use_delta: bool = True,
        mlp_hidden_dim: int = 64,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.use_delta = bool(use_delta)

        in_dim = self.input_dim * 2 if self.use_delta else self.input_dim

        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

        self.attn_pool = TemporalAttentionPooler(hidden_dim)

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, num_classes),
        )

    def _augment_delta(self, z_seq: torch.Tensor) -> torch.Tensor:
        dz = torch.zeros_like(z_seq)
        dz[:, 1:, :] = z_seq[:, 1:, :] - z_seq[:, :-1, :]
        return torch.cat([z_seq, dz], dim=-1)

    def forward(self, z_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        if z_seq.ndim != 3:
            raise ValueError(f"Expected z_seq [B, L, d], got {tuple(z_seq.shape)}")

        if z_seq.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected input_dim={self.input_dim}, got {z_seq.shape[-1]}"
            )

        if self.use_delta:
            x = self._augment_delta(z_seq)
        else:
            x = z_seq

        h_seq = self.input_proj(x)
        h_pool, attn = self.attn_pool(h_seq)
        logits = self.classifier(h_pool)

        return {
            "logits": logits,
            "h_seq": h_seq,
            "h_pool": h_pool,
            "attention": attn,
        }
