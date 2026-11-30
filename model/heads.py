"""多任务决策头：落子策略（Policy）、局面估值（Value）与掩码重建（Mask）。"""
import torch
import torch.nn as nn


class PolicyHead(nn.Module):
    """策略头：从 [CLS] 向量预测 225 个落子位置的 logits。"""

    def __init__(self, dim=512, hidden=256, n_actions=225):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, h_cls):
        return self.net(h_cls)


class ValueHead(nn.Module):
    """估值头：从 [CLS] 向量预测当前行棋方视角的胜率估值 [-1, 1]。"""

    def __init__(self, dim=512, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 1),
        )

    def forward(self, h_cls):
        return torch.tanh(self.net(h_cls)).squeeze(-1)


class MaskedCellHead(nn.Module):
    """掩码重建头：Phase 1 预训练专用，预测每个格子的原始类别（空/黑/白）。"""

    def __init__(self, dim=512, hidden=256, n_values=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_values),
        )

    def forward(self, h_cells):
        return self.net(h_cells)
