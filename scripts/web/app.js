const BOARD_SIZE = 15;
const CELL_SIZE = 38;
const PADDING = 30;
const CANVAS_SIZE = PADDING * 2 + CELL_SIZE * (BOARD_SIZE - 1);

const canvas = document.getElementById('bd');
const ctx = canvas.getContext('2d');
canvas.width = CANVAS_SIZE;
canvas.height = CANVAS_SIZE;

let board = createEmptyBoard();
let humanColor = 1;
let gameOver = false;
let isThinking = false;

const statusEl = document.getElementById('status');
const thinkingEl = document.getElementById('thinking');

function createEmptyBoard() {
  const rows = [];
  for (let r = 0; r < BOARD_SIZE; r++) {
    rows.push(Array(BOARD_SIZE).fill(0));
  }
  return rows;
}

function drawBoard() {
  ctx.clearRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  ctx.strokeStyle = '#5b4636';
  ctx.lineWidth = 1;

  // 绘制 15×15 棋盘网格线
  for (let i = 0; i < BOARD_SIZE; i++) {
    const pos = PADDING + i * CELL_SIZE;
    ctx.beginPath();
    ctx.moveTo(PADDING, pos);
    ctx.lineTo(CANVAS_SIZE - PADDING, pos);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(pos, PADDING);
    ctx.lineTo(pos, CANVAS_SIZE - PADDING);
    ctx.stroke();
  }

  // 绘制天元与四个星位
  const starPoints = [[3, 3], [3, 11], [11, 3], [11, 11], [7, 7]];
  for (const [r, c] of starPoints) {
    ctx.fillStyle = '#5b4636';
    ctx.beginPath();
    ctx.arc(PADDING + c * CELL_SIZE, PADDING + r * CELL_SIZE, 3.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // 绘制黑子与白子
  for (let r = 0; r < BOARD_SIZE; r++) {
    for (let c = 0; c < BOARD_SIZE; c++) {
      const stone = board[r][c];
      if (stone === 0) {
        continue;
      }
      const x = PADDING + c * CELL_SIZE;
      const y = PADDING + r * CELL_SIZE;
      ctx.beginPath();
      ctx.arc(x, y, CELL_SIZE * 0.42, 0, Math.PI * 2);
      ctx.fillStyle = stone === 1 ? '#202020' : '#f5f5f5';
      ctx.fill();
      ctx.strokeStyle = stone === 1 ? '#000' : '#888';
      ctx.stroke();
    }
  }
}

// 将鼠标点击的像素坐标换算为 15×15 交叉点行列
function eventToGridCoord(event) {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * CANVAS_SIZE / rect.width;
  const y = (event.clientY - rect.top) * CANVAS_SIZE / rect.height;
  const row = Math.round((y - PADDING) / CELL_SIZE);
  const col = Math.round((x - PADDING) / CELL_SIZE);
  return [row, col];
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {}),
  });
  return response.json();
}

async function fetchState() {
  const response = await fetch('/api/state');
  return response.json();
}

function updateView(state) {
  board = state.board;
  gameOver = state.over;
  drawBoard();
  statusEl.textContent = state.msg;
}

async function refreshState() {
  const state = await fetchState();
  updateView(state);
}

// 若对局未结束且轮到 AI，则请求后端落子并刷新界面
async function requestAiMoveIfNeeded() {
  const state = await fetchState();
  if (state.over || state.current_player === humanColor) {
    updateView(state);
    return;
  }

  isThinking = true;
  thinkingEl.textContent = 'AI 思考中…';
  const result = await postJson('/api/ai_move');
  isThinking = false;
  thinkingEl.textContent = '';
  updateView(result);
}

// 点击棋盘：换算格点，提交人类落子，成功后刷新界面并触发 AI 回应
canvas.addEventListener('click', async (event) => {
  if (gameOver || isThinking) {
    return;
  }
  const [row, col] = eventToGridCoord(event);
  if (row < 0 || row >= BOARD_SIZE || col < 0 || col >= BOARD_SIZE) {
    return;
  }
  if (board[row][col] !== 0) {
    return;
  }

  const state = await fetchState();
  if (state.current_player !== humanColor) {
    return;
  }

  const res = await postJson('/api/play', {r: row, c: col});
  if (!res.ok) {
    statusEl.textContent = res.msg || '非法落子';
    return;
  }
  updateView(res);
  if (!gameOver) {
    requestAiMoveIfNeeded();
  }
});

// 重开：读取选边并重置后端对局（人执白时立即由 AI 先下）
document.getElementById('restart').onclick = async () => {
  humanColor = Number(document.getElementById('side').value);
  await postJson('/api/reset', {human: humanColor});
  await refreshState();
  requestAiMoveIfNeeded();
};

// 悔棋：退回到轮到人类落子的局面
document.getElementById('undo').onclick = async () => {
  if (isThinking) {
    return;
  }
  const state = await postJson('/api/undo');
  updateView(state);
};

async function initGame() {
  await postJson('/api/reset', {human: humanColor});
  await refreshState();
  requestAiMoveIfNeeded();
}

initGame();
