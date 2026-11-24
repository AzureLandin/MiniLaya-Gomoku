"""五子棋规则：唯一真源。纯函数，只依赖 numpy 与 game.forbidden。

全项目（引擎、MCTS、教师数据、评估）的胜负与合法性判定都必须从这里取，
不要在别处再写一份。
"""
import numpy as np

from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE, DIRS
from game.forbidden import is_forbidden, forbidden_mask  # noqa: F401  对外统一从 rules 取


def in_bounds(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def opponent(player):
    return WHITE if player == BLACK else BLACK


def check_win(board, r, c):
    """board[r, c] 处的子是否形成五连（>=5，含长连）。空格返回 False。"""
    if not in_bounds(r, c) or board[r, c] == EMPTY:
        return False
    color = int(board[r, c])
    for dr, dc in DIRS:
        n = 1
        for sign in (1, -1):
            rr, cc = r + dr * sign, c + dc * sign
            while in_bounds(rr, cc) and board[rr, cc] == color:
                n += 1
                rr += dr * sign
                cc += dc * sign
        if n >= 5:
            return True
    return False


def move_is_legal(board, player, r, c, use_forbidden=True):
    """(r, c) 是否是该行棋方的合法落子点。"""
    if not in_bounds(r, c):
        return False
    if board[r, c] != EMPTY:
        return False
    if use_forbidden and player == BLACK and is_forbidden(board, r, c):
        return False
    return True


def legal_moves(board, player, use_forbidden=True):
    """全部合法落子点，行优先顺序（与历史实现一致，保证随机对局可复现）。"""
    empties = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
               if board[r, c] == EMPTY]
    if use_forbidden and player == BLACK:
        empties = [(r, c) for r, c in empties
                   if not is_forbidden(board, r, c)]
    return empties


def legal_mask(board, player, use_forbidden=True):
    """225 维 bool 掩码，True=合法。"""
    mask = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=bool)
    for r, c in legal_moves(board, player, use_forbidden):
        mask[r * BOARD_SIZE + c] = True
    return mask
