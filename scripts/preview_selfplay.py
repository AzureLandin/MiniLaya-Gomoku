"""【脚手架 / 临时脚本】模型自对弈预览图：下一盘棋，把关键帧画成图片。

用途：直观检查训练后模型的棋形与对局质量。
非正式代码，查看完可删除。

用法（远端）：python scripts/preview_selfplay.py --out checkpoints/selfplay_preview.png
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BOARD_SIZE, BLACK, WHITE
from game.game import Game
from player import ModelPlayer
from model.agent import GomokuAgent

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
        ax.scatter(x, y, s=95, c=STONE[c],
                   edgecolors="#777" if c == WHITE else "#000",
                   linewidths=0.6, zorder=2)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def main(ckpt, out, snapshots, temp, seed):
    rng = random.Random(seed)
    m = GomokuAgent()
    m.load_state_dict(torch.load(ckpt, map_location="cuda"))
    m.cuda().eval()

    game = Game()
    ai = ModelPlayer(m, "cuda")
    # 随机开局两手，避免每盘都一样
    for _ in range(2):
        cand = [(r, c) for r in range(6, 9) for c in range(6, 9) if game.board[r, c] == 0]
        game.play(*rng.choice(cand))

    frames = []
    snap = set(snapshots)
    steps = 0
    while not game.is_game_over() and steps < 300:
        if len(game.move_history) in snap:
            frames.append((game.board.copy(), f"move {len(game.move_history)}"))
        # 黑白用不同温度，制造一定多样性
        ai.temperature = temp if game.current_player == BLACK else 0.3
        mv = ai.choose(game.state)
        if not game.play(*mv):
            break
        steps += 1

    final = game.board.copy()
    winner_txt = ("Black wins" if game.winner == BLACK
                  else "White wins" if game.winner == WHITE else "draw")
    frames.append((final, f"final: {winner_txt} ({len(game.move_history)} moves)"))

    n = len(frames)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for k, (b, title) in enumerate(frames):
        axes[k].axis("on")
        draw(axes[k], b, title)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white")
    print(f"saved -> {out}  (winner={env.winner}, moves={len(env.move_history)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/gomoku/checkpoints/phase2_baseline.pt")
    ap.add_argument("--out", default="/root/gomoku/checkpoints/selfplay_preview.png")
    ap.add_argument("--snapshots", default="10,20,30,40,50")
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    snaps = [int(x) for x in a.snapshots.split(",") if x.strip()]
    main(a.ckpt, a.out, snaps, a.temp, a.seed)
