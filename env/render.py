"""棋盘渲染：终端文本输出 + 图片输出（为视觉输入扩展预留）。"""
import numpy as np
from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE

SYMBOLS = {EMPTY: ".", BLACK: "X", WHITE: "O"}


def render_text(board):
    """终端文本棋盘，带坐标。"""
    lines = ["   " + " ".join(f"{c:2d}" for c in range(BOARD_SIZE))]
    for r in range(BOARD_SIZE):
        row = " ".join(f"{SYMBOLS[int(board[r, c])]:>2}" for c in range(BOARD_SIZE))
        lines.append(f"{r:2d} {row}")
    return "\n".join(lines)


def render_image(board, cell_px=32):
    """渲染棋盘为 RGB 图片 (H,W,3) uint8。

    预留接口：视觉输入扩展时从这里取渲染图。
    TODO: 用 PIL/matplotlib 画网格+棋子。
    """
    raise NotImplementedError
