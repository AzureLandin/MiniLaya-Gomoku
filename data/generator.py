"""随机局面生成器与棋子优先掩码采样（供 Phase 1 预训练使用）。"""
import numpy as np

from game.game import Game
from game.rules import BOARD_SIZE, EMPTY


def random_position(min_moves=1, max_moves=80, rng=None):
    """随机落子 min_moves~max_moves 手，返回未终局的 (board, current_player)。"""
    if rng is None:
        rng = np.random.default_rng()

    game = Game(use_forbidden=False)
    n_steps = int(rng.integers(min_moves, max_moves + 1))

    for _ in range(n_steps):
        moves = game.legal_moves()
        if not moves:
            break
        idx = int(rng.integers(len(moves)))
        row, col = moves[idx]
        game.play(row, col)
        # 若恰好分出胜负，则回退一手以保证返回局面仍可继续行棋
        if game.is_over():
            game.undo(steps=1)
            break

    return game.board.copy(), game.current_player


def mask_indices_priority(board_flat, mask_ratio=0.15, half_from_stones=True, rng=None):
    """按「棋子优先」策略采样被遮盖的位置，返回 225 维布尔掩码。

    因为空点占棋盘绝大多数，若全盘纯随机抽样，模型只需一直猜「空」即可拿高分。
    因此一半掩码名额从有棋子的位置抽取，一半从其余格子抽取。
    """
    if rng is None:
        rng = np.random.default_rng()

    n_total = BOARD_SIZE * BOARD_SIZE
    n_mask = max(1, int(round(n_total * mask_ratio)))
    stone_indices = np.nonzero(board_flat != EMPTY)[0]
    all_indices = np.arange(n_total)

    if not half_from_stones or len(stone_indices) == 0:
        chosen = rng.choice(all_indices, size=min(n_mask, n_total), replace=False)
    else:
        n_from_stones = min(len(stone_indices), n_mask // 2)
        from_stones = rng.choice(stone_indices, size=n_from_stones, replace=False)

        remaining = np.setdiff1d(all_indices, from_stones)
        n_from_rest = min(n_mask - n_from_stones, len(remaining))
        from_rest = rng.choice(remaining, size=n_from_rest, replace=False)
        chosen = np.concatenate([from_stones, from_rest])

    mask_idx = np.zeros(n_total, dtype=bool)
    mask_idx[chosen] = True
    return mask_idx
