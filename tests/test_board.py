"""对局引擎单测：胜负判定、合法点、undo。

（规则层单测见 test_rules.py；禁手见 test_forbidden.py。）
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BLACK, WHITE
from game.game import Game
from game.rules import check_win


def test_horizontal_win():
    game = Game(use_forbidden=False)
    for i in range(5):
        game.board[7, 3 + i] = BLACK
    assert check_win(game.board, 7, 7)


def test_diagonal_win():
    game = Game(use_forbidden=False)
    for i in range(5):
        game.board[i, i] = WHITE
    assert check_win(game.board, 4, 4)


def test_no_win():
    game = Game(use_forbidden=False)
    for i in range(4):
        game.board[7, 3 + i] = BLACK
    assert not check_win(game.board, 7, 6)


def test_undo():
    game = Game(use_forbidden=False)
    game.play(7, 7)
    game.undo()
    assert game.board[7, 7] == 0 and game.current_player == BLACK


def test_legal_mask():
    game = Game(use_forbidden=False)
    game.play(7, 7)
    mask = game.legal_mask()
    assert mask.sum() == 224 and not mask[7 * 15 + 7]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
