"""模型输入契约：视角归一化 + 局面编码。

模型与 MCTS 都从这里取输入，不再从 data.dataset（训练数据管线）取，
避免推理侧依赖 torch.utils.data / npz 分片加载。
"""
import numpy as np
import torch

from game.constants import BLACK, WHITE, EMPTY  # noqa: F401  兼容旧导入


def side_to_move(board: np.ndarray) -> int:
    """由子数推断行棋方：黑先，双方交替，黑子数 = 白子数则为黑方走。"""
    n_black = int((board == BLACK).sum())
    n_white = int((board == WHITE).sum())
    return BLACK if n_black == n_white else WHITE


def to_perspective(board: np.ndarray, player: int = None) -> np.ndarray:
    """视角归一化（ISSUE-003）：转成「我方=1，对方=2」。

    黑方走保持不变；白方走交换 1/2；空点与 MASK(3) 不变。
    """
    if player is None:
        player = side_to_move(board)
    if player == BLACK:
        return board
    out = board.copy()
    out[board == BLACK] = WHITE
    out[board == WHITE] = BLACK
    return out


def encode(state, legal_mask=None):
    """把 GameState（-like）编码成 CPU 张量 (board, legal_mask)。

    state 需要 .board / .player / .legal_mask()。调用方负责 .to(device)。
    """
    board = torch.from_numpy(
        to_perspective(state.board, state.player).astype(np.int64))[None]
    if legal_mask is None:
        legal_mask = state.legal_mask()
    legal = torch.from_numpy(np.asarray(legal_mask, dtype=bool)[None])
    return board, legal
