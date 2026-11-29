"""随机合法局面生成器：Phase 1 数据源 + 数据增强。"""
import numpy as np

from game.constants import BOARD_SIZE, EMPTY
from game.game import Game


def random_position(min_moves=1, max_moves=80, rng=None):
    """随机走 min_moves..max_moves 手，返回 (board[15,15], current_player)。

    注意：会在一方获胜时提前停止并回退最后一手（保证局面未终局）。
    """
    rng = rng or np.random.default_rng()
    game = Game(use_forbidden=False)   # Phase 1 随机局面暂不判禁手
    n = rng.integers(min_moves, max_moves + 1)
    for _ in range(n):
        moves = game.legal_moves()
        if not moves:
            break
        r, c = moves[rng.integers(len(moves))]
        game.play(r, c)
        if game.is_game_over():
            game.undo()   # 回退制胜一手，保证局面可继续
            break
    return game.board.copy(), game.current_player


def random_positions_batch(n, **kw):
    boards = np.stack([random_position(rng=np.random.default_rng())[0] for _ in range(n)])
    return boards


def mask_cells(board, mask_ratio=0.15, mask_token=3, rng=None):
    """随机 mask 格子（全盘均匀）：返回 (masked_board, mask_indices)。

    masked_board 中被 mask 的格子值为 mask_token；
    mask_indices 为被 mask 的格子坐标列表 [(r,c),...]。
    """
    rng = rng or np.random.default_rng()
    masked = board.copy()
    flat = rng.random(BOARD_SIZE * BOARD_SIZE) < mask_ratio
    idx = np.nonzero(flat)[0]
    coords = [(int(i // BOARD_SIZE), int(i % BOARD_SIZE)) for i in idx]
    for r, c in coords:
        masked[r, c] = mask_token
    return masked, coords


def mask_indices_priority(board_flat, mask_ratio=0.15, half_from_stones=True, rng=None):
    """按棋子优先采样 mask 位置（ISSUE-001 修复）。

    每个被 mask 位置：一半概率从「有子的格子」中抽，一半从「全盘」抽。
    返回 225 维 bool 数组。

    理由：随机局面约82%是空格，均匀mask会让任务退化为"猜空"。
    """
    rng = rng or np.random.default_rng()
    n_total = BOARD_SIZE * BOARD_SIZE
    n_mask = max(1, int(round(n_total * mask_ratio)))
    stones = np.nonzero(board_flat != EMPTY)[0]
    empties_all = np.arange(n_total)

    if not half_from_stones or len(stones) == 0:
        chosen = rng.choice(empties_all, size=min(n_mask, n_total), replace=False)
    else:
        n_from_stones = min(len(stones), n_mask // 2)
        from_stones = rng.choice(stones, size=n_from_stones, replace=False)
        rest = np.setdiff1d(empties_all, from_stones)
        from_rest = rng.choice(rest, size=min(n_mask - n_from_stones, len(rest)), replace=False)
        chosen = np.concatenate([from_stones, from_rest])

    mask_idx = np.zeros(n_total, dtype=bool)
    mask_idx[chosen] = True
    return mask_idx
