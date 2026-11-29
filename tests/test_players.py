"""Player 协议与对局驱动单测（不加载真实权重，用 stub 模型）。"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE
from game.game import Game
from game.state import GameState
from player import (ModelPlayer, MCTSPlayer, HeuristicPlayer, RandomPlayer,
                    HumanPlayer, UndoRequested, QuitRequested)
from eval.arena import play_match


class StubModel(nn.Module):
    """输出均匀先验 / 0 价值的假模型，只为验证接口与合法性。"""

    def __init__(self):
        super().__init__()
        self.bias = torch.zeros(BOARD_SIZE * BOARD_SIZE)

    def forward(self, board, legal_mask=None):
        n = board.shape[0]
        return (self.bias.expand(n, -1), torch.zeros(n),
                torch.zeros(n, BOARD_SIZE * BOARD_SIZE, 3))


def test_all_players_return_legal():
    game = Game(use_forbidden=False)
    stub = StubModel()
    players = [
        RandomPlayer(seed=1),
        HeuristicPlayer(),
        ModelPlayer(stub, "cpu"),
        MCTSPlayer(stub, "cpu", n_simulations=4),
    ]
    for player in players:
        move = player.choose(game.state)
        assert game.state.move_is_legal(*move), (player.name, move)


def _state_with_line(player, color):
    stones = tuple((7, 3 + i, color) for i in range(4))
    board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    for r, c, v in stones:
        board[r, c] = v
    return GameState(board, player, EMPTY, stones, True)


def test_heuristic_takes_immediate_win():
    state = _state_with_line(BLACK, BLACK)
    move = HeuristicPlayer().choose(state)
    assert move in ((7, 2), (7, 7)), move


def test_heuristic_blocks_opponent_win():
    state = _state_with_line(WHITE, BLACK)
    move = HeuristicPlayer().choose(state)
    assert move in ((7, 2), (7, 7)), move


def test_heuristic_does_not_mutate_state():
    state = _state_with_line(BLACK, BLACK)
    before = state.board.copy()
    HeuristicPlayer().choose(state)
    assert np.array_equal(state.board, before)


def test_human_player_parse_and_controls():
    state = GameState.empty(use_forbidden=False)
    assert HumanPlayer(input_fn=lambda _: "7 7").choose(state) == (7, 7)
    for text, exc in (("u", UndoRequested), ("q", QuitRequested),
                      ("99 99", ValueError), ("abc", ValueError)):
        try:
            HumanPlayer(input_fn=lambda _: text).choose(state)
        except exc:
            pass
        else:
            raise AssertionError(f"{text} 未触发 {exc.__name__}")


def test_play_match_deterministic_with_seed():
    args = dict(n_games=2, use_forbidden=False, swap_colors=True, seed=42)
    first = play_match(HeuristicPlayer(), RandomPlayer(seed=7), **args)
    second = play_match(HeuristicPlayer(), RandomPlayer(seed=7), **args)
    assert first == second
    assert len(first) == 3 and abs(sum(first) - 1.0) < 1e-9
    assert all(0.0 <= x <= 1.0 for x in first)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
