"""规则层公开导出：棋盘常量、对局类 Game 与文本渲染函数。"""
from game.rules import BOARD_SIZE, EMPTY, BLACK, WHITE, DIRS
from game.game import Game, render_text

__all__ = [
    "BOARD_SIZE",
    "EMPTY",
    "BLACK",
    "WHITE",
    "DIRS",
    "Game",
    "render_text",
]
