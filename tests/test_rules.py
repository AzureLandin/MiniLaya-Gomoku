"""规则层回归测试：锁住 step 1 迁移前旧引擎的行为。

黄金轨迹的 sha1 是在重构前用旧 GomokuBoard 跑出来的，本文件要求新的
game.Game / game.GameState 逐手完全一致（棋盘字节 + 每步 行棋方/胜负/手数）。
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE
from game.game import Game
from game.rules import check_win, legal_moves, move_is_legal
from game.state import GameState, OK, OCCUPIED, OUT_OF_BOUNDS, FORBIDDEN, GAME_OVER

# ---------- 冻结的旧实现（oracle） ----------


def _oracle_check_win(board, row, col):
    """迁移前 env/board.py:GomokuBoard._check_win 的逐行副本。"""
    color = board[row, col]
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        count = 1
        for sign in (1, -1):
            r, c = row + dr * sign, col + dc * sign
            while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == color:
                count += 1
                r += dr * sign
                c += dc * sign
        if count >= 5:
            return True
    return False


def _oracle_legal_moves(board, player, use_forbidden):
    """迁移前 GomokuBoard.legal_moves 的逐行副本。"""
    from game.forbidden import is_forbidden
    empties = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
               if board[r, c] == EMPTY]
    if use_forbidden and player == BLACK:
        empties = [(r, c) for r, c in empties if not is_forbidden(board, r, c)]
    return empties


def _digest(factory, seed, steps, use_forbidden):
    """迁移前记录的黄金轨迹算法，逐字保持。"""
    rng = np.random.default_rng(seed)
    env = factory(use_forbidden=use_forbidden)
    rec = []
    played = 0
    while not env.is_game_over() and played < steps:
        moves = env.legal_moves()
        if not moves:
            break
        r, c = moves[int(rng.integers(len(moves)))]
        if not env.play(r, c):
            rec.append(("reject", r, c))
            break
        played += 1
        rec.append((int(env.current_player), int(env.winner), len(env.move_history)))
    h = hashlib.sha1()
    h.update(env.board.tobytes())
    h.update(repr(rec).encode())
    return h.hexdigest(), played, int(env.winner), len(env.move_history)


# 重构前用旧 GomokuBoard 生成，不得修改
GOLDEN = {
    (False, 1): ("aef1c4578627991cb8ea44dc364ab4fe23322e10", 135, 1, 135),
    (False, 2): ("4c9bf02ce5d5e88504940fa7e7013416fa57e245", 134, 2, 134),
    (False, 3): ("411df704ad52b30a92a8640b1768815daaea2d09", 147, 1, 147),
    (True, 1): ("fe24f15efa2bdae2d7355e4ab37fffcaa25fc237", 40, 0, 40),
    (True, 2): ("a33c2e2d6a7f6bd1964354b628adedcf6e7c0bf7", 40, 0, 40),
    (True, 3): ("96aa1a9b66ba10222fe24d5dd61f200921832efe", 40, 0, 40),
}


def _check_golden(factory):
    for (use_forbidden, seed), expect in GOLDEN.items():
        steps = 200 if not use_forbidden else 40
        got = _digest(factory, seed, steps, use_forbidden)
        assert got == expect, f"黄金轨迹不一致 {use_forbidden=} {seed=}: {got} != {expect}"


def test_golden_trace_game():
    _check_golden(Game)


# ---------- 规则 ----------


def mkboard(moves):
    b = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
    for r, c, v in moves:
        b[r, c] = v
    return b


def test_check_win_four_dirs():
    cases = [
        [(7, 3 + i, BLACK) for i in range(5)],
        [(3 + i, 7, BLACK) for i in range(5)],
        [(3 + i, 3 + i, BLACK) for i in range(5)],
        [(3 + i, 11 - i, WHITE) for i in range(5)],
    ]
    last = [(7, 7), (7, 7), (7, 7), (7, 7)]
    for stones, (r, c) in zip(cases, last):
        assert check_win(mkboard(stones), r, c)


def test_check_win_four_is_not_win():
    b = mkboard([(7, 3 + i, BLACK) for i in range(4)])
    assert not check_win(b, 7, 6)


def test_check_win_overline_counts_as_win():
    b = mkboard([(7, 3 + i, BLACK) for i in range(6)])
    assert check_win(b, 7, 5)


def test_check_win_empty_cell_is_false():
    # 旧实现在空格上可能误报（全空线同色 0），新实现必须返回 False
    assert not check_win(np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8), 7, 7)


def test_check_win_matches_oracle():
    rng = np.random.default_rng(0)
    for _ in range(300):
        b = rng.integers(0, 3, size=(BOARD_SIZE, BOARD_SIZE)).astype(np.int8)
        # 制造一些连子
        for _ in range(6):
            r, c = int(rng.integers(0, BOARD_SIZE)), int(rng.integers(0, BOARD_SIZE))
            b[r, c] = rng.integers(1, 3)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if b[r, c] == EMPTY:
                    continue
                assert check_win(b, r, c) == _oracle_check_win(b, r, c), (r, c)


def test_legal_moves_matches_oracle_and_order():
    from data.generator import random_position
    for seed in (11, 12):
        board, _ = random_position(min_moves=20, max_moves=40,
                                   rng=np.random.default_rng(seed))
        for player in (BLACK, WHITE):
            for uf in (False, True):
                assert legal_moves(board, player, uf) == _oracle_legal_moves(board, player, uf)
    # 行优先顺序
    moves = legal_moves(np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8), BLACK, False)
    assert moves[:2] == [(0, 0), (0, 1)] and moves[-1] == (BOARD_SIZE - 1, BOARD_SIZE - 1)


def test_move_is_legal_reasons():
    b = mkboard([(7, 7, BLACK)])
    assert move_is_legal(b, BLACK, 7, 8)
    assert not move_is_legal(b, BLACK, 7, 7)          # 占用
    assert not move_is_legal(b, BLACK, -1, 0)         # 越界
    assert not move_is_legal(b, BLACK, 0, BOARD_SIZE)  # 越界


def test_state_play_reasons():
    st = GameState.empty(use_forbidden=True)
    res = st.play(-1, 0)
    assert not res.ok and res.reason == OUT_OF_BOUNDS and res.state is st
    st2 = GameState(mkboard([(7, 7, BLACK)]), BLACK, EMPTY, ((7, 7, BLACK),), True)
    assert st2.play(7, 7).reason == OCCUPIED
    # 黑方三三禁手点：拒绝落子，局面不变
    b = mkboard([(7, 4, BLACK), (7, 5, BLACK), (5, 6, BLACK), (6, 6, BLACK)])
    st3 = GameState(b, BLACK, EMPTY, (), True)
    res3 = st3.play(7, 6)
    assert not res3.ok and res3.reason == FORBIDDEN and res3.state is st3


def test_state_play_is_immutable():
    st = GameState.empty(use_forbidden=False)
    res = st.play(7, 7)
    assert res.ok and res.reason == OK
    assert st.board[7, 7] == EMPTY and res.state.board[7, 7] == BLACK
    assert st.player == BLACK and res.state.player == WHITE


# ---------- 对局流程 ----------


def test_game_forbidden_rejected_keeps_turn():
    g = Game(use_forbidden=True)
    # 造一个黑方三三禁手局面需要连续黑子，改用 GameState 保证规则正确；
    # 这里验证 Game 层把失败原样传递且不推进回合。
    assert not g.play(-1, -1)
    assert g.last_reason == OUT_OF_BOUNDS
    assert g.current_player == BLACK and len(g.move_history) == 0
    assert g.play(7, 7) and g.current_player == WHITE
    assert not g.play(7, 7) and g.last_reason == OCCUPIED
    assert g.current_player == WHITE


def _forced_black_win():
    g = Game(use_forbidden=False)
    for r, c in [(7, 3), (0, 0), (7, 4), (0, 1), (7, 5), (0, 2), (7, 6), (0, 3), (7, 7)]:
        assert g.play(r, c), (r, c)
    return g


def test_game_win_and_stop():
    g = _forced_black_win()
    assert g.winner == BLACK and g.is_game_over() and g.result() == "black"
    assert g.play_detailed(9, 9).reason == GAME_OVER
    assert len(g.move_history) == 9


def test_game_undo_restores():
    g = _forced_black_win()
    g.undo()
    assert g.winner == EMPTY and not g.is_game_over()
    assert g.board[7, 7] == EMPTY
    assert g.current_player == BLACK and len(g.move_history) == 8
    g.undo(2)
    assert len(g.move_history) == 6 and g.current_player == BLACK


def test_game_undo_to_player():
    g = Game(use_forbidden=False)
    g.play(7, 7)      # 黑
    g.play(0, 0)      # 白
    assert g.current_player == BLACK
    assert g.undo_to(BLACK) == 2 and len(g.move_history) == 0
    g.play(7, 7)
    assert g.current_player == WHITE
    assert g.undo_to(BLACK) == 1 and len(g.move_history) == 0


def test_game_draw_detection():
    st = GameState(np.ones((BOARD_SIZE, BOARD_SIZE), dtype=np.int8), BLACK,
                   EMPTY, tuple([(0, 0, BLACK)] * (BOARD_SIZE * BOARD_SIZE)), False)
    assert st.is_over() and st.player == BLACK


def test_game_snapshot():
    g = Game(use_forbidden=False)
    g.play(7, 7)
    snap = g.snapshot()
    assert snap["current_player"] == WHITE and snap["over"] is False
    assert snap["last_move"] == [7, 7] and snap["moves"] == 1
    assert snap["result"] == "pending" and len(snap["board"]) == BOARD_SIZE


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name} ok")
