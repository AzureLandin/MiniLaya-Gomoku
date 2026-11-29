"""【脚手架 / 临时脚本】网页人机对弈服务。

只做三件事：加载权重、构造 Player、把 HTTP 请求转成对局动作。
规则与流程在 game/，走子在 player/，HTML/CSS/JS 在 web/ 静态文件里。

本地：
    python3 scripts/web_play.py --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
        --mcts 200 --no-forbidden --port 8000
    浏览器打开 http://127.0.0.1:8000/
远端：先 ssh -L 8000:127.0.0.1:8000 <远端>，再打开同一网址。
"""
import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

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
        self.human = human
        self.ai.color = WHITE if human == BLACK else BLACK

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


def make_handler(session, lock):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, obj, code=200, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length) or b"{}")

        def _static(self, name, ctype):
            path = STATIC / name
            if path.is_file():
                self._send(path.read_bytes(), ctype=ctype)
            else:
                self._send(b"not found", code=404, ctype="text/plain; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._static("index.html", "text/html; charset=utf-8")
            if path == "/app.js":
                return self._static("app.js", "application/javascript; charset=utf-8")
            if path == "/style.css":
                return self._static("style.css", "text/css; charset=utf-8")
            if path == "/api/state":
                with lock:
                    snap = session.snapshot()
                return self._send(snap)
            self._send({"ok": False}, code=404)

        def do_POST(self):
            path = self.path.split("?")[0]
            body = self._body()
            with lock:
                if path == "/api/reset":
                    session.reset(int(body.get("human", BLACK)))
                    out = {"ok": True}
                elif path == "/api/play":
                    ok = session.human_play(int(body["r"]), int(body["c"]))
                    out = {"ok": ok, "msg": session.msg() if ok else "非法落子"}
                elif path == "/api/ai_move":
                    out = {"ok": session.ai_move()}
                elif path == "/api/undo":
                    out = {"ok": True, "undone": session.undo()}
                else:
                    return self._send({"ok": False}, code=404)
                out.update(session.snapshot())
            self._send(out)

    return H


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

    lock = threading.RLock()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session, lock))
    print("模型", args.ckpt, "| AI", (f"MCTS {args.mcts}" if args.mcts else "直出"),
          "|", ("无禁手" if args.no_forbidden else "含禁手"))
    print(f"打开 http://{args.host}:{args.port}/ 开始"
          f"（远端请 ssh -L {args.port}:127.0.0.1:{args.port}）")
    server.serve_forever()


if __name__ == "__main__":
    main()
