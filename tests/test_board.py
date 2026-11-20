"""环境单元测试：胜负判定、合法点、undo。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.board import GomokuBoard, BLACK, WHITE


def test_horizontal_win():
    env = GomokuBoard(use_forbidden=False)
    for i in range(5):
        env.board[7, 3 + i] = BLACK
    assert env._check_win(7, 7)


def test_diagonal_win():
    env = GomokuBoard(use_forbidden=False)
    for i in range(5):
        env.board[i, i] = WHITE
    assert env._check_win(4, 4)


def test_no_win():
    env = GomokuBoard(use_forbidden=False)
    for i in range(4):
        env.board[7, 3 + i] = BLACK
    assert not env._check_win(7, 6)


def test_undo():
    env = GomokuBoard(use_forbidden=False)
    env.play(7, 7)
    env.undo()
    assert env.board[7, 7] == 0 and env.current_player == BLACK


def test_legal_mask():
    env = GomokuBoard(use_forbidden=False)
    env.play(7, 7)
    mask = env.legal_mask()
    assert mask.sum() == 224 and not mask[7 * 15 + 7]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
