"""三个决策头：policy（choice）、value（score）、masked-cell 重建。

对应 Laya 的 typed-decision：policy=choice(225选1)，value=score。
"""
import torch
import torch.nn as nn


def _mlp_head(dim, hidden, out_dim):
    return nn.Sequential(
        nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(hidden, out_dim),
    )


class PolicyHead(nn.Module):
    """512 -> 256 -> 225，输出每个落子点的 logits。"""

    def __init__(self, dim=512, hidden=256, n_actions=225):
        super().__init__()
        self.net = _mlp_head(dim, hidden, n_actions)

    def forward(self, h_cls):
        """h_cls: [B,512] -> logits [B,225]"""
        return self.net(h_cls)


class ValueHead(nn.Module):
    """512 -> 256 -> 1 -> tanh，当前行棋方视角的估值 [-1,1]。"""

    def __init__(self, dim=512, hidden=256):
        super().__init__()
        self.net = _mlp_head(dim, hidden, 1)

    def forward(self, h_cls):
        return torch.tanh(self.net(h_cls)).squeeze(-1)   # [B]


class MaskedCellHead(nn.Module):
    """512 -> 256 -> 3，作用在每个格子位置，Phase 1 专用。"""

    def __init__(self, dim=512, hidden=256, n_values=3):
        super().__init__()
        self.net = _mlp_head(dim, hidden, n_values)

    def forward(self, h_cells):
        """h_cells: [B,225,512] -> logits [B,225,3]"""
        return self.net(h_cells)
