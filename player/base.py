"""Player 协议：所有走子方（模型 / MCTS / 启发式 / 随机 / 人）的统一接口。

Player 只读 GameState，不做任何落子、不问是谁的回合；对局推进由 game.Game 负责。
这样前端只跟 Game + Player 打交道，换对手不需要改界面。
"""
from abc import ABC, abstractmethod
from typing import Tuple

from game.state import GameState

Move = Tuple[int, int]   # (row, col)


class Player(ABC):
    name = "player"

    def __init__(self, color=None):
        self.color = color

    @abstractmethod
    def choose(self, state: GameState) -> Move:
        """给定当前局面，返回合法落子点 (row, col)。"""
        raise NotImplementedError
