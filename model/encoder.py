"""Transformer Encoder 主干：棋盘输入编码 + 8 层 Pre-LN Transformer。"""
import torch
import torch.nn as nn

BOARD_SIZE = 15
N_CELLS = BOARD_SIZE * BOARD_SIZE
SEQ_LEN = 1 + N_CELLS


class InputEmbedding(nn.Module):
    """输入编码层：棋子状态编码 + 行列坐标编码 + token 类型编码。

    词表约定：0=空, 1=黑, 2=白, 3=[MASK]（仅 Phase 1 训练使用）。
    """

    def __init__(self, dim=512, dropout=0.1):
        super().__init__()
        self.cell_emb = nn.Embedding(4, dim)
        self.row_emb = nn.Embedding(BOARD_SIZE, dim)
        self.col_emb = nn.Embedding(BOARD_SIZE, dim)
        self.type_emb = nn.Embedding(2, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.dropout = nn.Dropout(dropout)

        nn.init.normal_(self.cell_emb.weight, std=0.02)
        nn.init.normal_(self.row_emb.weight, std=0.02)
        nn.init.normal_(self.col_emb.weight, std=0.02)
        nn.init.normal_(self.type_emb.weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, board):
        """输入 board [B, 15, 15]，输出 [B, 226, dim]。"""
        batch_size = board.shape[0]
        cells = board.reshape(batch_size, N_CELLS)

        # rows 形如 [0..0, 1..1, ..., 14..14]，cols 形如 [0..14, 0..14, ...]
        rows = torch.arange(BOARD_SIZE, device=board.device).repeat_interleave(BOARD_SIZE)
        cols = torch.arange(BOARD_SIZE, device=board.device).repeat(BOARD_SIZE)
        cell_types = torch.ones(batch_size, N_CELLS, dtype=torch.long, device=board.device)

        x = (
            self.cell_emb(cells)
            + self.row_emb(rows).unsqueeze(0)
            + self.col_emb(cols).unsqueeze(0)
            + self.type_emb(cell_types)
        )

        cls_types = torch.zeros(batch_size, 1, dtype=torch.long, device=board.device)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1) + self.type_emb(cls_types)

        x = torch.cat([cls_tokens, x], dim=1)
        return self.dropout(x)


class EncoderLayer(nn.Module):
    """单层 Pre-LN Transformer 编码器：注意力残差 + 前馈网络残差。"""

    def __init__(self, dim=512, heads=8, ffn_dim=2048, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        normed = self.ln1(x)
        attn_out = self.attn(normed, normed, normed, need_weights=False)[0]
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class GomokuEncoder(nn.Module):
    """完整棋盘编码主干：输入嵌入 + 多层编码器 + 末层归一化。"""

    def __init__(self, dim=512, layers=8, heads=8, ffn_dim=2048, dropout=0.1):
        super().__init__()
        self.input = InputEmbedding(dim, dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(dim, heads, ffn_dim, dropout) for _ in range(layers)]
        )
        self.final_ln = nn.LayerNorm(dim, eps=1e-5)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, board):
        """输入 board [B, 15, 15]，输出隐层表示 [B, 226, dim]。"""
        x = self.input(board)
        for layer in self.layers:
            x = layer(x)
        return self.final_ln(x)
