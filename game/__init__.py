"""五子棋规则与对局接口。"""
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
