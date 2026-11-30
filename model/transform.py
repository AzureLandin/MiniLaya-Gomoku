"""模型输入预处理：视角归一化与张量编码。"""
import numpy as np
import torch

from game.rules import BLACK, WHITE


def side_to_move(board: np.ndarray) -> int:
    # 黑先白后，黑白子数相等时轮黑方
    n_black = int((board == BLACK).sum())
    n_white = int((board == WHITE).sum())
    if n_black == n_white:
        return BLACK
    return WHITE


def to_perspective(board: np.ndarray, player: int = None) -> np.ndarray:
    """将棋盘转为当前行棋方视角：我方记为 1，对手记为 2。"""
    if player is None:
        player = side_to_move(board)
    if player == BLACK:
        return board.copy()

    out = board.copy()
    out[board == BLACK] = WHITE
    out[board == WHITE] = BLACK
    return out


def encode_game(game, legal_mask=None):
    """将 Game 编码为模型输入张量 (board [1, 15, 15], legal [1, 225])。"""
    persp_board = to_perspective(game.board, game.current_player)
    board_tensor = torch.from_numpy(persp_board.astype(np.int64)).unsqueeze(0)

    if legal_mask is None:
        legal_mask = game.legal_mask()
    legal_tensor = torch.from_numpy(np.asarray(legal_mask, dtype=bool)).unsqueeze(0)
    return board_tensor, legal_tensor
