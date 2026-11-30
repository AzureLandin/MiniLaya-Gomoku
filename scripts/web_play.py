"""网页人机对弈 Flask 后端服务。

只做三件事：加载权重、构造 Player、把 HTTP 请求转成对局动作。
规则与流程在 game/，走子在 player/，HTML/CSS/JS 在 scripts/web/ 静态文件里。

本地：
    python3 scripts/web_play.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
        --mcts 200 --no-forbidden --port 8000
    浏览器打开 http://127.0.0.1:8000/
远端：先 ssh -L 8000:127.0.0.1:8000 <远端>，再打开同一网址。
"""
import argparse
import sys
import threading
from pathlib import Path
from typing import Optional

import torch
from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.constants import BLACK, WHITE
from game.game import Game
from model.agent import GomokuAgent
from player import ModelPlayer, MCTSPlayer

STATIC = Path(__file__).resolve().parent / "web"
WINNER_TXT = {BLACK: "黑胜", WHITE: "白胜"}


class Session:
    """一个共享对局。所有访问由外部 RLock 串行化（含多秒的 MCTS）。"""

    def __init__(self, model, device, mcts, cpuct, use_forbidden):
        self.model, self.device = model, device
        self.mcts, self.cpuct = mcts, cpuct
        self.use_forbidden = use_forbidden
        self.game = Game(use_forbidden=use_forbidden)
        self.human = BLACK
        self.ai = (MCTSPlayer(model, device, n_simulations=mcts, c_puct=cpuct)
                   if mcts > 0 else ModelPlayer(model, device))
        self.ai.color = WHITE

    def reset(self, human):
        self.game = Game(use_forbidden=self.use_forbidden)
        self.human = human if human in (BLACK, WHITE) else BLACK
        self.ai.color = WHITE if self.human == BLACK else BLACK

    def msg(self):
        winner = self.game.winner
        if winner in (BLACK, WHITE):
            return ("你赢了！" if winner == self.human else "AI 胜") \
                + f" ({WINNER_TXT[winner]})"
        if self.game.is_game_over():
            return "平局"
        return ("你执" + ("黑" if self.human == BLACK else "白") + "，"
                + ("该你走" if self.game.current_player == self.human else "AI 走"))

    def snapshot(self):
        return {**self.game.snapshot(), "msg": self.msg(), "human": self.human}

    def human_play(self, r, c):
        if self.game.is_game_over() or self.game.current_player != self.human:
            return False
        return self.game.play(r, c)

    def ai_move(self):
        if self.game.is_game_over() or self.game.current_player == self.human:
            return False
        move = self.ai.choose(self.game.state)
        if move is None or not self.game.play(*move):
            return False
        return True

    def undo(self):
        return self.game.undo_to(self.human)


def create_app(session: Session, lock: Optional[threading.RLock] = None) -> Flask:
    """构建 Flask 应用，挂载静态资源与对弈 JSON 接口。"""
    lock = lock or threading.RLock()
    app = Flask(__name__, static_folder=str(STATIC), static_url_path="")

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/state")
    def api_state():
        with lock:
            return jsonify(session.snapshot())

    @app.post("/api/reset")
    def api_reset():
        body = request.get_json(silent=True) or {}
        with lock:
            session.reset(int(body.get("human", BLACK)))
            return jsonify({"ok": True, **session.snapshot()})

    @app.post("/api/play")
    def api_play():
        body = request.get_json(silent=True) or {}
        if "r" not in body or "c" not in body:
            return jsonify({"ok": False, "msg": "缺少坐标参数"}), 400
        try:
            r, c = int(body["r"]), int(body["c"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "msg": "坐标参数无效"}), 400
        with lock:
            ok = session.human_play(r, c)
            snap = session.snapshot()
            if not ok:
                snap["msg"] = "非法落子"
            return jsonify({"ok": ok, **snap})

    @app.post("/api/ai_move")
    def api_ai_move():
        with lock:
            ok = session.ai_move()
            return jsonify({"ok": ok, **session.snapshot()})

    @app.post("/api/undo")
    def api_undo():
        with lock:
            undone = session.undo()
            return jsonify({"ok": True, "undone": undone, **session.snapshot()})

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/phase2_mixed_aug_20261109.pt")
    ap.add_argument("--mcts", type=int, default=0, help="0=模型直出")
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--no-forbidden", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = GomokuAgent().to(args.device)
    model.load_state_dict(
        torch.load(args.ckpt, map_location=args.device, weights_only=True))
    model.eval()
    session = Session(model, args.device, args.mcts, args.cpuct,
                      use_forbidden=not args.no_forbidden)
    app = create_app(session)

    print("模型", args.ckpt, "| AI", (f"MCTS {args.mcts}" if args.mcts else "直出"),
          "|", ("无禁手" if args.no_forbidden else "含禁手"))
    print(f"打开 http://{args.host}:{args.port}/ 开始"
          f"（远端请 ssh -L {args.port}:127.0.0.1:{args.port}）")
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
