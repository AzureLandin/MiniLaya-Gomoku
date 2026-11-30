"""决策型五子棋 Agent：单次前向同时输出策略、估值与格子重建 logits。"""
import torch.nn as nn

from model.encoder import GomokuEncoder, N_CELLS
from model.heads import PolicyHead, ValueHead, MaskedCellHead


class GomokuAgent(nn.Module):
    """封装 Transformer 主干与三个任务头。"""

    def __init__(self, dim=512, layers=8, heads=8, ffn_dim=2048,
                 head_hidden=256, dropout=0.1):
        super().__init__()
        self.encoder = GomokuEncoder(dim, layers, heads, ffn_dim, dropout)
        self.policy_head = PolicyHead(dim, head_hidden, N_CELLS)
        self.value_head = ValueHead(dim, head_hidden)
        self.mask_head = MaskedCellHead(dim, head_hidden)

    def forward(self, board, legal_mask=None):
        """
        参数：
            board:      [B, 15, 15] long，取值 {0, 1, 2, 3}
            legal_mask: [B, 225] bool（可选），False 表示非法落子点

        返回：
            (policy_logits [B, 225], value [B], cell_logits [B, 225, 3])
        """
        hidden = self.encoder(board)
        h_cls = hidden[:, 0]
        h_cells = hidden[:, 1:]

        policy_logits = self.policy_head(h_cls)
        if legal_mask is not None:
            # 用有限负数 -1e4 屏蔽非法位置，避免 -inf 在计算损失时产生 NaN
            policy_logits = policy_logits.masked_fill(~legal_mask, -1e4)

        value = self.value_head(h_cls)
        cell_logits = self.mask_head(h_cells)
        return policy_logits, value, cell_logits


def count_parameters(model):
    """统计模型总参数量。"""
    total = 0
    for param in model.parameters():
        total += param.numel()
    return total
