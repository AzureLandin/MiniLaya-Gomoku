"""【脚手架 / 临时脚本】终端人机对弈：人 vs 选定 checkpoint 模型。

用途：直观体验当前基座（phase2_mixed_aug_20261109.pt）棋力，支持直接出子或 MCTS。
非正式代码，验证完可删除 / 并入正式入口。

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

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.board import GomokuBoard, BOARD_SIZE, BLACK, WHITE
from env.render import render_text
from model.agent import GomokuAgent
from eval.arena import model_move
from mcts.search import MCTS

NAME = {BLACK: "黑(X)", WHITE: "白(O)"}


def ai_move(model, mcts, env, device):
    if mcts is not None:
        return mcts.best_move(env)
    return model_move(model, env, device)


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
    mcts = MCTS(model, device, n_simulations=a.mcts, c_puct=a.cpuct) if a.mcts > 0 else None

    human = BLACK if a.human == "black" else WHITE
    env = GomokuBoard(use_forbidden=not a.no_forbidden)

    print(f"模型 {a.ckpt} | 你执{NAME[human]} | AI "
          + (f"MCTS {a.mcts} 次模拟" if mcts else "直接出子")
          + (" | 无禁手" if a.no_forbidden else " | 含禁手"))
    print("输入: 行 列 (0-14)，如 '7 7'；u=悔棋  q=认输\n")

    while not env.is_game_over():
        print(render_text(env.board))
        cur = env.current_player
        if cur == human:
            raw = input(f"\n{NAME[cur]} 该你走 > ").strip().lower()
            if raw == "q":
                print("认输，AI 胜。")
                return
            if raw == "u":
                # 撤销人+AI 各一步
                for _ in range(2):
                    if env.move_history:
                        env.undo()
                continue
            try:
                r, c = map(int, raw.split())
            except ValueError:
                print("格式错误，请输入 '行 列'")
                continue
            if not env.play(r, c):
                print("非法落子（占用/越界/禁手），重试")
                continue
        else:
            t = time.monotonic()
            with torch.inference_mode():
                mv = ai_move(model, mcts, env, device)
            dt = time.monotonic() - t
            if mv is None or not env.play(*mv):
                print("AI 返回非法落子，对局终止")
                return
            print(f"\nAI({NAME[cur]}) 走 {mv[0]} {mv[1]}  用时 {dt:.2f}s\n")

    print(render_text(env.board))
    w = env.winner
    if w in (BLACK, WHITE):
        print(("你赢了！" if w == human else "AI 胜") + f"  ({NAME[w]})")
    else:
        print("平局")


if __name__ == "__main__":
    main()
