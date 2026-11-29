"""人类走子：从输入函数读 '行 列'，并把悔棋/认输作为控制异常处理。

前端决定如何取得输入（终端 input、HTTP 请求等），Player 只负责解析与校验。
"""
from .base import Player


class UndoRequested(Exception):
    """玩家请求悔棋。"""


class QuitRequested(Exception):
    """玩家请求认输 / 退出。"""


class HumanPlayer(Player):
    name = "human"

    def __init__(self, input_fn=None, color=None):
        super().__init__(color)
        self.input_fn = input_fn if input_fn is not None else input

    def choose(self, state):
        raw = self.input_fn("该你走（行 列；u=悔棋 q=认输）> ").strip().lower()
        if raw == "u":
            raise UndoRequested
        if raw == "q":
            raise QuitRequested
        try:
            r, c = map(int, raw.split())
        except ValueError:
            raise ValueError("格式错误，请输入 '行 列'") from None
        if not state.move_is_legal(r, c):
            raise ValueError("非法落子（占用/越界/禁手）")
        return (r, c)
