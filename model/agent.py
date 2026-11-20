"""Agent 封装：board tensor -> (policy_logits, value, cell_logits)。

对 Laya 的对应：单次前传、非自回归、typed decision 输出。
"""
import torch
import torch.nn as nn

from model.encoder import GomokuEncoder, N_CELLS
from model.heads import PolicyHead, ValueHead, MaskedCellHead


class GomokuAgent(nn.Module):
    def __init__(self, dim=512, layers=8, heads=8, ffn_dim=2048,
                 head_hidden=256, dropout=0.1):
        super().__init__()
        self.encoder = GomokuEncoder(dim, layers, heads, ffn_dim, dropout)
        self.policy_head = PolicyHead(dim, head_hidden, N_CELLS)
        self.value_head = ValueHead(dim, head_hidden)
        self.mask_head = MaskedCellHead(dim, head_hidden)

    def forward(self, board, legal_mask=None):
        """
        board:      [B,15,15] long, 取值 {0,1,2,3}（3=MASK 仅训练用）
        legal_mask: [B,225] bool，可选；给出时非法位置 logits 置 -inf

        返回: policy_logits [B,225], value [B], cell_logits [B,225,3]
        """
        hidden = self.encoder(board)              # [B,226,dim]
        h_cls, h_cells = hidden[:, 0], hidden[:, 1:]

        policy_logits = self.policy_head(h_cls)   # [B,225]
        if legal_mask is not None:
            # 用有限大负数而非 -inf：-inf 在 KL/CE 中会与 0 目标相乘产生 NaN
            policy_logits = policy_logits.masked_fill(~legal_mask, -1e4)
        value = self.value_head(h_cls)            # [B]
        cell_logits = self.mask_head(h_cells)     # [B,225,3]
        return policy_logits, value, cell_logits

    @torch.no_grad()
    def act(self, board, legal_mask=None, temperature=1.0):
        """推理接口：返回 (最佳动作 index, 概率分布, 估值)。"""
        logits, value, _ = self.forward(board, legal_mask)
        probs = torch.softmax(logits / temperature, dim=-1)
        return probs.argmax(-1), probs, value


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
