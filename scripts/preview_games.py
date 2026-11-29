"""【脚手架 / 临时脚本】随机对局预览图：跑几盘随机对局，把关键帧画成图片。

用途：直观检查 env/generator 产出的局面长什么样（对应 ISSUE-002 的诊断）。
非正式代码，验证完可删除。

用法：python scripts/preview_games.py --games 3 --out /tmp/opencode/random_games.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE
from game.game import Game

BG = "#e8c98f"
LINE = "#5b4636"
STONE = {BLACK: "#202020", WHITE: "#f5f5f5"}


def draw(ax, board, title):
    ax.set_xlim(-0.8, BOARD_SIZE - 0.2)
    ax.set_ylim(-0.8, BOARD_SIZE - 0.2)
    ax.set_facecolor(BG)
    for i in range(BOARD_SIZE):
        ax.axhline(i, color=LINE, lw=0.6, zorder=1)
        ax.axvline(i, color=LINE, lw=0.6, zorder=1)
    ys, xs = np.nonzero(board)
    for y, x in zip(ys, xs):
        c = int(board[y, x])
        ax.scatter(x, y, s=95, c=STONE[c], edgecolors="#777" if c == WHITE else "#000",
                   linewidths=0.6, zorder=2)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def play_random(rng, record_at=None):
    """随机下完一局（无禁手，保证能结束），返回 (board, winner, frames)。"""
    game = Game(use_forbidden=False)
    frames = []
    record_at = record_at or []
    snap = set(record_at)
    step = 0
    while not game.is_game_over():
        moves = game.legal_moves()
        if not moves:
            break
        r, c = moves[rng.integers(len(moves))]
        game.play(r, c)
        step = len(game.move_history)
        if step in snap:
            frames.append((game.board.copy(), f"move {step}"))
    return game.board.copy(), game.winner, frames


def main(n_games, out):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(n_games, 3, figsize=(9, 3 * n_games))
    if n_games == 1:
        axes = axes.reshape(1, 3)
    for g in range(n_games):
        board, winner, frames = play_random(rng, record_at=[10, 40])
        # 如果对局太短，补最后一个局面
        while len(frames) < 2:
            frames.append((board, "final"))
        final = (board, f"final ({'black' if winner==BLACK else 'white' if winner==WHITE else 'draw'} wins)")
        panels = frames[:2] + [final]
        for k, (b, t) in enumerate(panels):
            draw(axes[g][k], b, f"game {g+1} - {t}")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white")
    print(f"saved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--out", default="/tmp/opencode/random_games.png")
    a = ap.parse_args()
    main(a.games, a.out)
