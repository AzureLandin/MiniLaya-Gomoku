"""【脚手架 / 临时脚本】终端人机对弈：人 vs 任意 Player。

只依赖 game.Game + player.Player，对局流程与规则都不在本文件里。

用法（远端 /root/gomoku）：
    source /opt/dtk/env.sh
    python3 scripts/play_human.py \
        --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
        --human black --mcts 200 --no-forbidden

输入坐标格式：行 列（0-14），如 "7 7"；u 悔棋，q 认输退出。
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BLACK, WHITE
from game.game import Game
from env.render import render_text
from model.agent import GomokuAgent
from player import ModelPlayer, MCTSPlayer, HumanPlayer, UndoRequested, QuitRequested

NAME = {BLACK: "黑(X)", WHITE: "白(O)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/phase2_mixed_aug_20261109.pt")
    ap.add_argument("--human", choices=["black", "white"], default="black")
    ap.add_argument("--mcts", type=int, default=0, help="MCTS 模拟次数，0=直接出子")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--no-forbidden", action="store_true", help="无禁手自由规则")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = a.device
    model = GomokuAgent().to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device, weights_only=True))
    model.eval()

    ai = (MCTSPlayer(model, device, n_simulations=a.mcts, c_puct=a.cpuct)
          if a.mcts > 0 else ModelPlayer(model, device))
    human = HumanPlayer()

    human_color = BLACK if a.human == "black" else WHITE
    ai.color = WHITE if human_color == BLACK else BLACK
    human.color = human_color
    game = Game(use_forbidden=not a.no_forbidden)

    print(f"模型 {a.ckpt} | 你执{NAME[human_color]} | AI "
          + (f"MCTS {a.mcts} 次模拟" if a.mcts > 0 else "直接出子")
          + (" | 无禁手" if a.no_forbidden else " | 含禁手"))
    print("输入: 行 列 (0-14)，如 '7 7'；u=悔棋  q=认输\n")

    while not game.is_game_over():
        print(render_text(game.board))
        if game.current_player == human_color:
            try:
                move = human.choose(game.state)
            except UndoRequested:
                n = game.undo_to(human_color)
                print(f"\n已回退 {n} 手\n")
                continue
            except QuitRequested:
                print("认输，AI 胜。")
                return
            except ValueError as exc:
                print(exc)
                continue
        else:
            begun = time.monotonic()
            move = ai.choose(game.state)
            print(f"\nAI({NAME[game.current_player]}) 走 {move[0]} {move[1]}  "
                  f"用时 {time.monotonic() - begun:.2f}s\n")
        if not game.play(*move):
            print("落子失败，对局终止")
            return

    print(render_text(game.board))
    winner = game.winner
    if winner in (BLACK, WHITE):
        print(("你赢了！" if winner == human_color else "AI 胜") + f"  ({NAME[winner]})")
    else:
        print("平局")


if __name__ == "__main__":
    main()
