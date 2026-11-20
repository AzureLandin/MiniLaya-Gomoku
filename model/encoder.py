"""Transformer encoder 主干：输入编码（格子+轴位置+类型）+ 8层 pre-LN encoder。"""
import torch
import torch.nn as nn

BOARD_SIZE = 15
N_CELLS = BOARD_SIZE * BOARD_SIZE          # 225
SEQ_LEN = 1 + N_CELLS                      # 226 = [CLS] + 225 cells


class InputEmbedding(nn.Module):
    """格子值 embedding + row/col 轴位置编码 + token 类型 embedding。

    vocab: 0=空, 1=黑, 2=白, 3=[MASK]
    """

    def __init__(self, dim=512, dropout=0.1):
        super().__init__()
        self.cell_emb = nn.Embedding(4, dim)
        self.row_emb = nn.Embedding(BOARD_SIZE, dim)
        self.col_emb = nn.Embedding(BOARD_SIZE, dim)
        self.type_emb = nn.Embedding(2, dim)      # 0=CLS, 1=cell
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.dropout = dropout and nn.Dropout(dropout)

        nn.init.normal_(self.cell_emb.weight, std=0.02)
        nn.init.normal_(self.row_emb.weight, std=0.02)
        nn.init.normal_(self.col_emb.weight, std=0.02)
        nn.init.normal_(self.type_emb.weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, board):
        """board: [B, 15, 15] long/int -> [B, 226, dim]"""
        B = board.shape[0]
        cells = board.reshape(B, N_CELLS)                       # [B,225]
        rows = torch.arange(BOARD_SIZE, device=board.device).repeat_interleave(BOARD_SIZE)
        cols = torch.arange(BOARD_SIZE, device=board.device).repeat(BOARD_SIZE)

        x = (self.cell_emb(cells)
             + self.row_emb(rows)[None]
             + self.col_emb(cols)[None]
             + self.type_emb(torch.ones(B, N_CELLS, dtype=torch.long, device=board.device)))

        cls = self.cls_token.expand(B, -1, -1) \
            + self.type_emb(torch.zeros(B, 1, dtype=torch.long, device=board.device))
        x = torch.cat([cls, x], dim=1)                          # [B,226,dim]
        return self.dropout(x) if self.dropout else x


class EncoderLayer(nn.Module):
    """pre-LN Transformer encoder layer: x + MHSA(LN(x)), x + FFN(LN(x))。"""

    def __init__(self, dim=512, heads=8, ffn_dim=2048, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim, eps=1e-5)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, h, need_weights=False)[0])
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class GomokuEncoder(nn.Module):
    """完整主干：输入编码 + L 层 encoder + final LN。"""

    def __init__(self, dim=512, layers=8, heads=8, ffn_dim=2048, dropout=0.1):
        super().__init__()
        self.input = InputEmbedding(dim, dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(dim, heads, ffn_dim, dropout) for _ in range(layers)
        )
        self.final_ln = nn.LayerNorm(dim, eps=1e-5)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, board):
        """board: [B,15,15] -> hidden [B,226,dim]"""
        x = self.input(board)
        for layer in self.layers:
            x = layer(x)
        return self.final_ln(x)
