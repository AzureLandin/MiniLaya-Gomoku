"""局面值对象：棋盘 + 行棋方 + 结果 + 落子历史。

play() 不修改自身，返回新状态——搜索和前端可以安全共享同一局面。
落子失败不影响局面（禁手当前语义为「拒绝落子」，不是判负）。
"""
import numpy as np

from game import rules
from game.constants import BOARD_SIZE, EMPTY, BLACK

# play() 的结果原因
OK = "ok"
OCCUPIED = "occupied"
OUT_OF_BOUNDS = "out_of_bounds"
FORBIDDEN = "forbidden"
GAME_OVER = "game_over"


class MoveResult:
    """一次落子的结果。失败时 state 就是落子前的状态。"""

    __slots__ = ("ok", "reason", "state")

    def __init__(self, ok, reason, state):
        self.ok = ok
        self.reason = reason
        self.state = state

    def __repr__(self):
        return f"MoveResult(ok={self.ok}, reason={self.reason!r})"


class GameState:
    """一局棋的完整局面。

    history: ((row, col, player), ...)，按落子顺序。
    winner:  EMPTY=未分胜负，BLACK/WHITE=已分胜负。
    终局判负/判和等变体规则留给上层裁决，本层只表示落子成五。
    """

    __slots__ = ("board", "player", "winner", "history", "use_forbidden")

    def __init__(self, board, player=BLACK, winner=EMPTY, history=(),
                 use_forbidden=True):
        self.board = board
        self.player = player
        self.winner = winner
        self.history = tuple(history)
        self.use_forbidden = use_forbidden

    @classmethod
    def empty(cls, use_forbidden=True):
        return cls(np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8),
                   BLACK, EMPTY, (), use_forbidden)

    def copy(self):
        return GameState(self.board.copy(), self.player, self.winner,
                         self.history, self.use_forbidden)

    # ---------- 查询 ----------

    def is_over(self):
        return self.winner != EMPTY or len(self.history) >= BOARD_SIZE * BOARD_SIZE

    def legal_moves(self):
        return rules.legal_moves(self.board, self.player, self.use_forbidden)

    def legal_mask(self):
        return rules.legal_mask(self.board, self.player, self.use_forbidden)

    def move_is_legal(self, r, c):
        return rules.move_is_legal(self.board, self.player, r, c,
                                   self.use_forbidden)

    # ---------- 推进 ----------

    def play(self, r, c):
        """落子，返回 MoveResult；成功时 result.state 是新局面。"""
        if self.is_over():
            return MoveResult(False, GAME_OVER, self)
        if not self.move_is_legal(r, c):
            if not rules.in_bounds(r, c):
                reason = OUT_OF_BOUNDS
            elif self.board[r, c] != EMPTY:
                reason = OCCUPIED
            else:
                reason = FORBIDDEN
            return MoveResult(False, reason, self)

        board = self.board.copy()
        board[r, c] = self.player
        winner = self.player if rules.check_win(board, r, c) else EMPTY
        return MoveResult(True, OK, GameState(
            board, rules.opponent(self.player), winner,
            self.history + ((r, c, self.player),), self.use_forbidden))

    def undo(self):
        """回退一手，返回新状态。"""
        if not self.history:
            return self
        rest = self.history[:-1]
        r, c, player = self.history[-1]
        board = self.board.copy()
        board[r, c] = EMPTY
        return GameState(board, player, EMPTY, rest, self.use_forbidden)
