"""MCTS 规则回归：锁住「树内也用正式规则」这一行为变化。

旧实现子树只用 board == EMPTY 判合法，黑方可在树内下禁手点；
现在 MCTSNode 持有 GameState，禁手模式全程拒绝。
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BOARD_SIZE, EMPTY, BLACK
from game.game import Game
from game.state import GameState
from mcts.search import MCTS, MCTSNode


class StubModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.zeros(BOARD_SIZE * BOARD_SIZE)

    def forward(self, board, legal_mask=None):
        n = board.shape[0]
        return (self.bias.expand(n, -1), torch.zeros(n),
                torch.zeros(n, BOARD_SIZE * BOARD_SIZE, 3))


def forbidden_state():
    """黑方三三禁手局面：(7,6) 是禁手点。"""
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    for r, c in ((7, 4), (7, 5), (5, 6), (6, 6)):
        board[r, c] = BLACK
    return GameState(board, BLACK, EMPTY, (), True)


FORBIDDEN_IDX = 7 * BOARD_SIZE + 6


def test_forbidden_move_rejected_by_state():
    state = forbidden_state()
    result = state.play(7, 6)
    assert not result.ok and result.state is state


def test_tree_expansion_excludes_forbidden():
    """根节点与树内节点都从 GameState.legal_mask 取合法点。"""
    mcts = MCTS(StubModel(), "cpu", n_simulations=4)
    state = forbidden_state()
    for node in (MCTSNode(state), MCTSNode(state)):  # 根 / 任意树内节点同构
        mcts._expand(node)
        assert FORBIDDEN_IDX not in set(node.legal_idx.tolist())
        assert node.legal_idx.tolist() == list(
            np.nonzero(node.state.legal_mask())[0])


def test_search_distribution_zero_on_forbidden():
    mcts = MCTS(StubModel(), "cpu", n_simulations=8)
    probs = mcts.search(forbidden_state())
    assert probs[FORBIDDEN_IDX] == 0.0
    assert abs(probs.sum() - 1.0) < 1e-6


def test_no_forbidden_mode_allows_same_point():
    state = forbidden_state()
    state.use_forbidden = False
    mcts = MCTS(StubModel(), "cpu", n_simulations=4)
    root = MCTSNode(state)
    mcts._expand(root)
    assert FORBIDDEN_IDX in set(root.legal_idx.tolist())


def test_best_move_always_legal():
    mcts = MCTS(StubModel(), "cpu", n_simulations=4)
    for use_forbidden in (False, True):
        game = Game(use_forbidden=use_forbidden)
        game.play(7, 7)
        move = mcts.best_move(game.state)
        assert game.state.move_is_legal(*move), (use_forbidden, move)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
