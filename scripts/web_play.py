"""网页人机对弈 Flask 后端服务。

职责：加载模型权重、维护当前棋局全局状态、提供静态页面与 JSON 对弈接口。
用法示例：
    python3 scripts/web_play.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
        --mcts 200 --no-forbidden --port 8000
"""
import argparse
import sys
import threading
from pathlib import Path

import torch
from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.game import Game
from game.rules import BLACK, WHITE
from model.agent import GomokuAgent
from player import MCTSPlayer, ModelPlayer

STATIC_DIR = Path(__file__).resolve().parent / "web"
WINNER_TEXT = {
    BLACK: "黑胜",
    WHITE: "白胜",
}

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
lock = threading.Lock()

# 共享单局状态（由线程锁串行保护）
use_forbidden = True
human_color = BLACK
game = Game(use_forbidden=True)
ai_player = None


def configure(model, device, mcts_sims=0, cpuct=1.5, forbidden=True):
    """初始化 AI 对手并重置棋局状态。"""
    global use_forbidden, human_color, game, ai_player
    use_forbidden = forbidden
    human_color = BLACK
    game = Game(use_forbidden=use_forbidden)
    if mcts_sims > 0:
        ai_player = MCTSPlayer(model, device, n_simulations=mcts_sims, c_puct=cpuct)
    else:
        ai_player = ModelPlayer(model, device)


def status_message():
    """生成网页顶部状态栏的提示文字。"""
    if game.winner in (BLACK, WHITE):
        prefix = "你赢了！" if game.winner == human_color else "AI 胜"
        return f"{prefix} ({WINNER_TEXT[game.winner]})"
    if game.is_over():
        return "平局"

    side_text = "黑" if human_color == BLACK else "白"
    turn_text = "该你走" if game.current_player == human_color else "AI 走"
    return f"你执{side_text}，{turn_text}"


def make_response_data(ok=True, msg=None, undone=None):
    """组装返回给前端的统一 JSON 响应体。"""
    data = game.snapshot()
    data["human"] = human_color
    data["msg"] = status_message() if msg is None else msg
    data["ok"] = ok
    if undone is not None:
        data["undone"] = undone
    return data


@app.get("/")
def index():
    """返回棋盘首页 HTML。"""
    return app.send_static_file("index.html")


@app.get("/api/state")
def api_state():
    """查询当前棋局状态。"""
    with lock:
        return jsonify(make_response_data())


@app.post("/api/reset")
def api_reset():
    """重新开局，参数 {'human': 1 或 2}。"""
    global game, human_color
    body = request.get_json(silent=True) or {}
    try:
        requested_side = int(body.get("human", BLACK))
    except (TypeError, ValueError):
        requested_side = BLACK

    with lock:
        human_color = requested_side if requested_side in (BLACK, WHITE) else BLACK
        game = Game(use_forbidden=use_forbidden)
        return jsonify(make_response_data(ok=True))


@app.post("/api/play")
def api_play():
    """人类玩家落子，参数 {'r': row, 'c': col}。"""
    body = request.get_json(silent=True) or {}
    if "r" not in body or "c" not in body:
        return jsonify({"ok": False, "msg": "缺少坐标参数"}), 400
    try:
        row = int(body["r"])
        col = int(body["c"])
    except (TypeError, ValueError):
        return jsonify({"ok": False, "msg": "坐标参数无效"}), 400

    with lock:
        if game.is_over() or game.current_player != human_color:
            ok = False
        else:
            ok = game.play(row, col)
        msg = None if ok else "非法落子"
        return jsonify(make_response_data(ok=ok, msg=msg))


@app.post("/api/ai_move")
def api_ai_move():
    """触发 AI 思考并落子一步。"""
    with lock:
        ok = False
        if ai_player is not None and not game.is_over() and game.current_player != human_color:
            move = ai_player.choose(game)
            if move is not None:
                ok = game.play(move[0], move[1])
        return jsonify(make_response_data(ok=ok))


@app.post("/api/undo")
def api_undo():
    """执行悔棋，回退到玩家待落子局面。"""
    with lock:
        undone = game.undo_to(human_color)
        return jsonify(make_response_data(ok=True, undone=undone))


def main():
    parser = argparse.ArgumentParser(description="五子棋网页人机对弈 Flask 后端")
    parser.add_argument("--ckpt", default="checkpoints/phase2_mixed_aug_20261109.pt")
    parser.add_argument("--mcts", type=int, default=0, help="MCTS 模拟次数，0 表示模型直接出子")
    parser.add_argument("--cpuct", type=float, default=1.5)
    parser.add_argument("--no-forbidden", action="store_true", help="关闭黑方禁手（自由规则）")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = GomokuAgent().to(args.device)
    model.load_state_dict(torch.load(args.ckpt, map_location=args.device, weights_only=True))
    model.eval()

    configure(
        model,
        args.device,
        mcts_sims=args.mcts,
        cpuct=args.cpuct,
        forbidden=not args.no_forbidden,
    )

    ai_mode = f"MCTS {args.mcts}" if args.mcts > 0 else "直出"
    rule_mode = "无禁手" if args.no_forbidden else "含禁手"
    print(f"模型 {args.ckpt} | AI {ai_mode} | {rule_mode}")
    print(f"打开浏览器访问 http://{args.host}:{args.port}/ 开始对弈")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
