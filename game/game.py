"""对局门面：一局棋的回合推进、悔棋、结果与快照。

前端（CLI / 网页）与 Player 只依赖本类，不再各自维护棋盘循环。
规则全部委托给 game.rules / GameState，本类只负责流程和状态替换。
"""
from game.constants import EMPTY, BLACK, WHITE
from game.state import GameState


class Game:
    """可变对局。属性名沿用旧引擎（board / current_player / winner / move_history）。"""

    def __init__(self, use_forbidden=True):
        self._state = GameState.empty(use_forbidden)
        self.last_reason = "ok"

    # ---------- 局面（只读视图） ----------

    @property
    def board(self):
        """当前棋盘（int8 数组）。返回内部数组，兼容旧代码的临时读写。"""
        return self._state.board

    @property
    def current_player(self):
        return self._state.player

    @property
    def winner(self):
        return self._state.winner

    @property
    def move_history(self):
        return list(self._state.history)

    @property
    def use_forbidden(self):
        return self._state.use_forbidden

    @property
    def state(self):
        """当前 GameState（值对象，供 Player 读取）。"""
        return self._state

    def is_game_over(self):
        return self._state.is_over()

    def legal_moves(self):
        return self._state.legal_moves()

    def legal_mask(self):
        return self._state.legal_mask()

    # ---------- 推进 ----------

    def play(self, r, c):
        """落子，返回 bool（旧签名）。失败原因见 last_reason。"""
        return self.play_detailed(r, c).ok

    def play_detailed(self, r, c):
        """落子，返回 MoveResult（含失败原因）。"""
        result = self._state.play(r, c)
        self.last_reason = result.reason
        if result.ok:
            self._state = result.state
        return result

    def undo(self, plies=1):
        """回退 plies 手（默认 1）。"""
        for _ in range(max(0, plies)):
            self._state = self._state.undo()

    def undo_to(self, player):
        """回退到指定玩家待走的状态（人机悔棋用）。

        当前轮到 player：退 2 手（AI + 人）；否则退 1 手（人刚走完）。
        返回实际回退手数。
        """
        n = len(self._state.history)
        plies = min(2 if self._state.player == player else 1, n)
        self.undo(plies)
        return plies

    def copy(self):
        new = type(self)(self._state.use_forbidden)
        new._state = self._state.copy()
        new.last_reason = self.last_reason
        return new

    # ---------- 展示与序列化 ----------

    def result(self):
        """'pending' | 'black' | 'white' | 'draw'。"""
        if self._state.winner == BLACK:
            return "black"
        if self._state.winner == WHITE:
            return "white"
        return "draw" if self._state.is_over() else "pending"

    def snapshot(self):
        """给前端的可序列化局面（web API 直接返回这个）。"""
        hist = self._state.history
        return {
            "board": self._state.board.tolist(),
            "current_player": int(self._state.player),
            "winner": int(self._state.winner),
            "over": bool(self._state.is_over()),
            "result": self.result(),
            "last_move": list(hist[-1][:2]) if hist else None,
            "moves": len(hist),
        }
