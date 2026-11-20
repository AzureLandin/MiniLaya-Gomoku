"""【脚手架 / 临时脚本】网页人机对弈：浏览器棋盘点击落子 vs 选定 checkpoint。

用途：直观体验基座模型棋力。Python 起本地 HTTP 服务，前端 Canvas 棋盘，
点击交叉点落子，后端用模型直出或 MCTS 应招。
非正式代码，验证完可删除 / 并入正式入口。

用法（远端 /root/gomoku）：
    source /opt/dtk/env.sh
    python3 scripts/web_play.py \
        --ckpt checkpoints/phase2_mixed_aug_20261109.pt \
        --mcts 200 --no-forbidden --port 8000

本地浏览器（SSH 端口转发后）：
    ssh -L 8000:127.0.0.1:8000 <远端>  # 已在跑则跳过
    打开 http://127.0.0.1:8000/
"""
import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env.board import GomokuBoard, BOARD_SIZE, BLACK, WHITE
from model.agent import GomokuAgent
from eval.arena import model_move
from mcts.search import MCTS

HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>五子棋人机对弈</title>
<style>
  body{font-family:system-ui,sans-serif;background:#f3efe6;margin:0;
       display:flex;flex-direction:column;align-items:center;padding:16px}
  h1{font-size:18px;margin:4px 0 12px}
  #bar{display:flex;gap:12px;align-items:center;margin-bottom:10px;flex-wrap:wrap;justify-content:center}
  #status{font-size:14px;min-height:20px}
  button{padding:6px 14px;font-size:14px;border-radius:6px;border:1px solid #999;
         background:#fff;cursor:pointer}
  button:disabled{opacity:.4;cursor:default}
  canvas{background:#e8c98f;border-radius:6px;box-shadow:0 2px 8px #0002;touch-action:none}
  .opt{font-size:13px}
</style></head><body>
<h1>五子棋 · 人机对弈</h1>
<div id="bar">
  <span class="opt">我执
    <select id="side"><option value="1">黑(先)</option><option value="2">白(后)</option></select></span>
  <button id="restart">重开</button>
  <button id="undo">悔棋</button>
  <span id="thinking"></span>
</div>
<div id="status">点击交叉点落子</div>
<canvas id="bd" width="600" height="600"></canvas>
<script>
const N=15, CELL=38, PAD=30, W=PAD*2+CELL*(N-1);
const cv=document.getElementById('bd'), ctx=cv.getContext('2d');
cv.width=W; cv.height=W;
let board=Array.from({length:N},()=>Array(N).fill(0));
let human=1, over=false, busy=false;
const statusEl=document.getElementById('status'), thinkEl=document.getElementById('thinking');

function draw(){
  ctx.clearRect(0,0,W,W);
  ctx.strokeStyle='#5b4636'; ctx.lineWidth=1;
  for(let i=0;i<N;i++){const p=PAD+i*CELL;
    ctx.beginPath();ctx.moveTo(PAD,p);ctx.lineTo(W-PAD,p);ctx.stroke();
    ctx.beginPath();ctx.moveTo(p,PAD);ctx.lineTo(p,W-PAD);ctx.stroke();}
  // 星位
  [[3,3],[3,11],[11,3],[11,11],[7,7]].forEach(([r,c])=>{
    ctx.fillStyle='#5b4636';ctx.beginPath();
    ctx.arc(PAD+c*CELL,PAD+r*CELL,3.5,0,7);ctx.fill();});
  for(let r=0;r<N;r++)for(let c=0;c<N;c++){const v=board[r][c];if(!v)continue;
    const x=PAD+c*CELL,y=PAD+r*CELL;
    ctx.beginPath();ctx.arc(x,y,CELL*0.42,0,7);
    ctx.fillStyle=v==1?'#202020':'#f5f5f5';ctx.fill();
    ctx.strokeStyle=v==1?'#000':'#888';ctx.stroke();}
}
function xy(e){const b=cv.getBoundingClientRect();
  const x=(e.clientX-b.left)*W/b.width, y=(e.clientY-b.top)*W/b.height;
  return [Math.round((y-PAD)/CELL), Math.round((x-PAD)/CELL)];}
async function post(url,body){const r=await fetch(url,{method:'POST',
  headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  return r.json();}
async function refresh(){const s=await (await fetch('/api/state')).json();
  board=s.board; over=s.over; draw();
  statusEl.textContent=s.msg; }
async function aiIfNeeded(){const s=await (await fetch('/api/state')).json();
  if(s.over||s.current==human)return;
  busy=true; thinkEl.textContent='AI 思考中…';
  const r=await post('/api/ai_move'); busy=false; thinkEl.textContent='';
  board=r.board; over=r.over; draw();
  statusEl.textContent=r.msg; }
cv.addEventListener('click',async e=>{
  if(over||busy)return;
  const [r,c]=xy(e);
  if(r<0||r>=N||c<0||c>=N||board[r][c]!=0)return;
  const s=await (await fetch('/api/state')).json();
  if(s.current!=human)return;
  const res=await post('/api/play',{r,c});
  if(!res.ok){statusEl.textContent=res.msg||'非法落子';return;}
  board=res.board; over=res.over; draw(); statusEl.textContent=res.msg;
  if(!over) aiIfNeeded();});
document.getElementById('restart').onclick=async()=>{
  human=+document.getElementById('side').value;
  await post('/api/reset',{human}); over=false; await refresh(); aiIfNeeded();};
document.getElementById('undo').onclick=async()=>{
  if(busy)return; await post('/api/undo'); await refresh();};
(async()=>{await post('/api/reset',{human}); await refresh(); aiIfNeeded();})();
</script></body></html>"""

WINNER_TXT = {0: "进行中", 1: "黑胜", 2: "白胜", 3: "黑禁手判负"}


class State:
    def __init__(self, model, device, mcts, use_forbidden):
        self.model, self.device, self.mcts = model, device, mcts
        self.use_forbidden = use_forbidden
        self.env = GomokuBoard(use_forbidden=use_forbidden)
        self.human = BLACK

    def reset(self, human):
        self.env = GomokuBoard(use_forbidden=self.use_forbidden)
        self.human = human

    def msg(self):
        w = self.env.winner
        if w in (BLACK, WHITE):
            return ("你赢了！" if w == self.human else "AI 胜") + f" ({WINNER_TXT[w]})"
        if self.env.is_game_over():
            return "平局"
        return ("你执" + ("黑" if self.human == BLACK else "白")
                + "，" + ("该你走" if self.env.current_player == self.human else "AI 走"))

    def snapshot(self):
        return {"board": self.env.board.tolist(),
                "current": int(self.env.current_player),
                "winner": int(self.env.winner),
                "over": bool(self.env.is_game_over()),
                "msg": self.msg()}


def make_handler(state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 静音
            pass

        def _send(self, obj, code=200, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path == "/":
                self._send(HTML.encode(), ctype="text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._send(state.snapshot())
            else:
                self._send({"ok": False}, 404)

        def do_POST(self):
            b = self._body()
            if self.path == "/api/reset":
                state.reset(int(b.get("human", BLACK)))
                self._send({"ok": True})
            elif self.path == "/api/play":
                if state.env.is_game_over():
                    self._send({"ok": False, "msg": "对局已结束", **state.snapshot()})
                    return
                ok = state.env.play(int(b["r"]), int(b["c"]))
                self._send({"ok": ok, "msg": state.msg() if ok else "非法落子",
                            **state.snapshot()})
            elif self.path == "/api/ai_move":
                if not state.env.is_game_over():
                    with torch.inference_mode():
                        mv = (state.mcts.best_move(state.env) if state.mcts
                              else model_move(state.model, state.env, state.device))
                    if mv is not None:
                        state.env.play(*mv)
                self._send(state.snapshot())
            elif self.path == "/api/undo":
                for _ in range(2):
                    if state.env.move_history:
                        state.env.undo()
                self._send(state.snapshot())
            else:
                self._send({"ok": False}, 404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/phase2_mixed_aug_20261109.pt")
    ap.add_argument("--mcts", type=int, default=0)
    ap.add_argument("--cpuct", type=float, default=1.5)
    ap.add_argument("--no-forbidden", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    model = GomokuAgent().to(a.device)
    model.load_state_dict(torch.load(a.ckpt, map_location=a.device, weights_only=True))
    model.eval()
    mcts = MCTS(model, a.device, n_simulations=a.mcts, c_puct=a.cpuct) if a.mcts > 0 else None
    state = State(model, a.device, mcts, use_forbidden=not a.no_forbidden)

    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    print(f"模型 {a.ckpt} | AI " + (f"MCTS {a.mcts}" if mcts else "直出")
          + (" | 无禁手" if a.no_forbidden else " | 含禁手"))
    print(f"打开 http://{a.host}:{a.port}/ 开始（远端请做端口转发 ssh -L {a.port}:127.0.0.1:{a.port}）")
    srv.serve_forever()


if __name__ == "__main__":
    main()
