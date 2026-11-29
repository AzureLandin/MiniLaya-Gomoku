const N = 15, CELL = 38, PAD = 30, W = PAD * 2 + CELL * (N - 1);
const cv = document.getElementById('bd'), ctx = cv.getContext('2d');
cv.width = W; cv.height = W;
let board = Array.from({length: N}, () => Array(N).fill(0));
let human = 1, over = false, busy = false;
const statusEl = document.getElementById('status');
const thinkEl = document.getElementById('thinking');

function draw() {
  ctx.clearRect(0, 0, W, W);
  ctx.strokeStyle = '#5b4636';
  ctx.lineWidth = 1;
  for (let i = 0; i < N; i++) {
    const p = PAD + i * CELL;
    ctx.beginPath(); ctx.moveTo(PAD, p); ctx.lineTo(W - PAD, p); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(p, PAD); ctx.lineTo(p, W - PAD); ctx.stroke();
  }
  [[3, 3], [3, 11], [11, 3], [11, 11], [7, 7]].forEach(([r, c]) => {
    ctx.fillStyle = '#5b4636';
    ctx.beginPath(); ctx.arc(PAD + c * CELL, PAD + r * CELL, 3.5, 0, 7); ctx.fill();
  });
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const v = board[r][c];
    if (!v) continue;
    const x = PAD + c * CELL, y = PAD + r * CELL;
    ctx.beginPath(); ctx.arc(x, y, CELL * 0.42, 0, 7);
    ctx.fillStyle = v == 1 ? '#202020' : '#f5f5f5'; ctx.fill();
    ctx.strokeStyle = v == 1 ? '#000' : '#888'; ctx.stroke();
  }
}

function xy(e) {
  const b = cv.getBoundingClientRect();
  const x = (e.clientX - b.left) * W / b.width;
  const y = (e.clientY - b.top) * W / b.height;
  return [Math.round((y - PAD) / CELL), Math.round((x - PAD) / CELL)];
}

async function post(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})
  });
  return r.json();
}

function show(s) {
  board = s.board; over = s.over; draw();
  statusEl.textContent = s.msg;
}

async function refresh() {
  show(await (await fetch('/api/state')).json());
}

async function aiIfNeeded() {
  const s = await (await fetch('/api/state')).json();
  if (s.over || s.current_player == human) { show(s); return; }
  busy = true; thinkEl.textContent = 'AI 思考中…';
  const r = await post('/api/ai_move');
  busy = false; thinkEl.textContent = '';
  show(r);
}

cv.addEventListener('click', async e => {
  if (over || busy) return;
  const [r, c] = xy(e);
  if (r < 0 || r >= N || c < 0 || c >= N || board[r][c] != 0) return;
  const s = await (await fetch('/api/state')).json();
  if (s.current_player != human) return;
  const res = await post('/api/play', {r, c});
  if (!res.ok) { statusEl.textContent = res.msg || '非法落子'; return; }
  show(res);
  if (!over) aiIfNeeded();
});

document.getElementById('restart').onclick = async () => {
  human = +document.getElementById('side').value;
  await post('/api/reset', {human});
  await refresh();
  aiIfNeeded();
};
document.getElementById('undo').onclick = async () => {
  if (busy) return;
  show(await post('/api/undo'));
};

(async () => {
  await post('/api/reset', {human});
  await refresh();
  aiIfNeeded();
})();
