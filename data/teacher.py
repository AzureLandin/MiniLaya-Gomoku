"""Rapfi 老师引擎封装（Gomocup 协议）：常驻进程通信与自对弈数据生成。"""
import queue
import subprocess
import threading
import time
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from game.rules import BLACK, BOARD_SIZE, EMPTY, check_win, opponent

Move = Tuple[int, int]
Stone = Tuple[Move, int]

DEFAULT_ENGINE = "pbrain-rapfi"
VALUE_SCALE = 1000.0


def parse_move(line: str) -> Optional[Move]:
    """解析引擎返回的坐标行 'row,col'。"""
    parts = line.split(",")
    if len(parts) != 2:
        return None
    row_str = parts[0].strip()
    col_str = parts[1].strip()
    if not (row_str.isdigit() and col_str.isdigit()):
        return None
    row = int(row_str)
    col = int(col_str)
    if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
        return (row, col)
    return None


def parse_eval(lines: Iterable[str]) -> Optional[float]:
    """从引擎搜索日志中提取最后一个 Eval 评分。"""
    val = None
    for line in lines:
        if "Eval" not in line:
            continue
        for token in line.split("|"):
            token = token.strip()
            if token.startswith("Eval"):
                try:
                    val = float(token.split()[1])
                except (IndexError, ValueError):
                    pass
    return val


class RapfiEngine:
    """Rapfi 常驻子进程管理器：负责棋盘通信、局面分析与整局自对弈采样。

    可通过 engine_path 与 cwd 指定本地 Rapfi 可执行文件路径及工作目录。
    """

    def __init__(self, engine_path: str = DEFAULT_ENGINE, cwd: Optional[str] = None,
                 timeout_turn: int = 100, threads: int = 2,
                 max_memory_mb: int = 256, startup_timeout: float = 30.0,
                 search_timeout: float = 10.0):
        if timeout_turn < 100:
            raise ValueError("timeout_turn 需 >= 100，否则引擎会退化为不搜索")
        if search_timeout <= 0:
            raise ValueError("search_timeout 必须大于 0")

        self.search_timeout = search_timeout
        self.process = subprocess.Popen(
            [engine_path],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        # 初始化棋盘尺寸与搜索参数
        self._send("START 15")
        self._wait_for_ok(startup_timeout)
        self._send(f"INFO thread_num {threads}")
        self._send(f"INFO timeout_turn {timeout_turn}")
        self._send(f"INFO max_memory {max_memory_mb}")
        self._drain(0.3)

    def _read_loop(self):
        for line in self.process.stdout:
            self._queue.put(line.rstrip("\n"))

    def _send(self, command: str):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _wait_for_ok(self, timeout: float):
        deadline = time.time() + timeout
        while time.time() < deadline:
            left = deadline - time.time()
            try:
                line = self._queue.get(timeout=left).strip()
            except queue.Empty:
                return False
            if line.startswith("OK"):
                return True
        return False

    def _wait_for_move(self, timeout: float):
        deadline = time.time() + timeout
        lines: List[str] = []
        while time.time() < deadline:
            left = deadline - time.time()
            try:
                line = self._queue.get(timeout=left).strip()
            except queue.Empty:
                return None, lines
            if not line:
                continue
            lines.append(line)
            move = parse_move(line)
            if move is not None:
                return move, lines
        return None, lines

    def _drain(self, timeout: float):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                self._queue.get(timeout=0.02)
            except queue.Empty:
                return

    def best_move(self, stones: Sequence[Stone], timeout: Optional[float] = None):
        """将棋盘落子序列发给引擎，返回 (最优坐标, 搜索日志行列表)。"""
        if timeout is None:
            timeout = self.search_timeout
        self._send("BOARD")
        for (row, col), color in stones:
            self._send(f"{row},{col},{color}")
        self._send("DONE")
        return self._wait_for_move(timeout)

    def analyze(self, stones: Sequence[Stone], timeout: Optional[float] = None) -> dict:
        """分析局面并返回最佳落子、one-hot 策略分布和归一化估值。"""
        best, lines = self.best_move(stones, timeout=timeout)
        raw_eval = parse_eval(lines)

        policy = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)
        if best is not None:
            policy[best[0] * BOARD_SIZE + best[1]] = 1.0

        if raw_eval is None:
            value = 0.0
        else:
            value = float(np.tanh(raw_eval / VALUE_SCALE))

        return {
            "best": best,
            "raw_eval": raw_eval,
            "value": value,
            "policy": policy,
        }

    def selfplay_game(self, max_moves: int = 80, opening: Optional[Sequence[Move]] = None) -> dict:
        """让引擎自对弈一局，返回整局局面、策略标签、过程估值与回填终局胜负。"""
        board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        stones: List[Stone] = []
        boards, colors, policies, evals = [], [], [], []
        color = BLACK

        # 1. 摆好随机开局（未提供开局时默认黑方先下天元）
        init_moves = opening if opening else [(BOARD_SIZE // 2, BOARD_SIZE // 2)]
        for row, col in init_moves:
            if board[row, col] != EMPTY:
                continue
            board[row, col] = color
            stones.append(((row, col), color))
            color = opponent(color)

        # 2. 引擎交替思考并推进棋局，记录每一步的局面与落子标签
        winner = EMPTY
        for _ in range(max_moves - len(stones)):
            info = self.analyze(stones)
            move = info["best"]
            if move is None:
                break
            row, col = move
            if board[row, col] != EMPTY:
                break

            boards.append(board.copy())
            colors.append(color)
            policies.append(info["policy"])
            raw_eval = 0.0 if info["raw_eval"] is None else float(info["raw_eval"])
            evals.append(raw_eval)

            board[row, col] = color
            stones.append(((row, col), color))
            if check_win(board, row, col):
                winner = color
                break
            color = opponent(color)

        # 3. 根据终局胜者，站在每步各自的行棋方视角回填价值标签 (+1/-1/0)
        values = []
        for move_color in colors:
            if winner == EMPTY:
                values.append(0.0)
            elif winner == move_color:
                values.append(1.0)
            else:
                values.append(-1.0)

        return {
            "boards": boards,
            "policies": policies,
            "values": values,
            "evals": evals,
            "winner": winner,
        }

    def close(self):
        """向引擎发送退出指令并关闭子进程。"""
        try:
            self._send("END")
        except (BrokenPipeError, ValueError):
            pass
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
