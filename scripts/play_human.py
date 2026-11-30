"""终端人机对弈入口：支持模型直出或 MCTS 增强、禁手开关、悔棋与认输。

用法示例：
    python3 scripts/play_human.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
        --human black --mcts 200 --no-forbidden
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.game import Game, render_text
from game.rules import BLACK, WHITE
from model.agent import GomokuAgent
from player import MCTSPlayer, ModelPlayer

PLAYER_NAME = {
    BLACK: "黑(X)",
    WHITE: "白(O)",
}


def read_human_command(game):
    """读取终端玩家输入，返回 ('move', (row, col)) / ('undo', None) / ('quit', None)。"""
    while True:
        raw = input("该你走（行 列；u=悔棋 q=认输）> ").strip().lower()
        if raw == "u":
            return "undo", None
        if raw == "q":
            return "quit", None

        parts = raw.split()
        if len(parts) != 2:
            print("格式错误，请输入两个整数，如 '7 7'")
            continue
        try:
            row = int(parts[0])
            col = int(parts[1])
        except ValueError:
            print("坐标必须为整数，请重新输入")
            continue

        if not game.move_is_legal(row, col):
            print("非法落子（位置被占、越界或触犯禁手），请重下")
            continue
        return "move", (row, col)


def main():
    parser = argparse.ArgumentParser(description="五子棋终端人机对弈")
    parser.add_argument("--ckpt", default="checkpoints/phase2_mixed_aug_20261109.pt")
    parser.add_argument("--human", choices=["black", "white"], default="black")
    parser.add_argument("--mcts", type=int, default=0, help="MCTS 模拟次数，0 表示模型直接出子")
    parser.add_argument("--cpuct", type=float, default=1.5)
    parser.add_argument("--no-forbidden", action="store_true", help="关闭黑方禁手（自由规则）")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = GomokuAgent().to(args.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device, weights_only=True))
    model.eval()

    if args.mcts > 0:
        ai_player = MCTSPlayer(model, args.device, n_simulations=args.mcts, c_puct=args.cpuct)
        ai_mode = f"MCTS {args.mcts} 次模拟"
    else:
        ai_player = ModelPlayer(model, args.device)
        ai_mode = "模型直出"

    human_color = BLACK if args.human == "black" else WHITE
    use_forbidden = not args.no_forbidden
    rule_mode = "无禁手" if args.no_forbidden else "含禁手"
    game = Game(use_forbidden=use_forbidden)

    print(f"模型: {args.ckpt} | 你执{PLAYER_NAME[human_color]} | AI: {ai_mode} | 规则: {rule_mode}")
    print("输入坐标: 行 列 (0-14)，例如 '7 7'；u=悔棋，q=认输\n")

    while not game.is_over():
        print(render_text(game.board))
        if game.current_player == human_color:
            action, move = read_human_command(game)
            if action == "undo":
                steps = game.undo_to(human_color)
                print(f"\n已回退 {steps} 手\n")
                continue
            if action == "quit":
                print("你已认输，AI 获胜。")
                return
        else:
            start_time = time.monotonic()
            move = ai_player.choose(game)
            if move is None:
                print("AI 无合法落子点，对局结束。")
                break
            elapsed = time.monotonic() - start_time
            print(f"\nAI({PLAYER_NAME[game.current_player]}) 落子 {move[0]} {move[1]}（用时 {elapsed:.2f}s）\n")

        if not game.play(move[0], move[1]):
            print("落子失败，对局终止。")
            return

    print(render_text(game.board))
    if game.winner == human_color:
        print(f"你赢了！({PLAYER_NAME[game.winner]})")
    elif game.winner in (BLACK, WHITE):
        print(f"AI 获胜 ({PLAYER_NAME[game.winner]})")
    else:
        print("平局")


if __name__ == "__main__":
    main()
