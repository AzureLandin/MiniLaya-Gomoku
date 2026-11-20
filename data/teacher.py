"""老师引擎接入：Rapfi（Gomocup 协议）为主，alpha-beta 为兜底。

协议与性能实测细节见 docs/RAPFI.md。

坐标约定：引擎使用 0 基坐标 (x, y)，且与我们的 board[row, col] 一一对应，
即发送 "row,col"、接收 "row,col"。

颜色约定：1 = 黑，2 = 白（与 env.board 一致）。
"""
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from env.board import BOARD_SIZE, EMPTY, BLACK, WHITE

Move = Tuple[int, int]
Stone = Tuple[Move, int]          # ((row, col), color)

DEFAULT_ENGINE = "/root/rapfi/pbrain-rapfi-linux-clang-avx2"
DEFAULT_CWD = "/root/rapfi"

# 引擎评分 -> 概率分布的缩放温度（经验值，可校准）
DIST_TEMPERATURE = 200.0
# 引擎评分 -> [-1,1] 估值的缩放（经验值，可校准）
VALUE_SCALE = 1000.0


def prepare_depth_config(cwd: str, depth: int) -> Path:
    """使用相同基础配置生成深度配置；已存在但不一致时拒绝覆盖。"""
    if not 2 <= depth <= 200:
        raise ValueError("depth 需在 [2, 200]")
    cwd_path = Path(cwd)
    src = (cwd_path / "config.toml").read_text(encoding="utf-8")
    marker = "max_search_depth = 99"
    if src.count(marker) != 1:
        raise ValueError("基础配置中无法唯一定位 max_search_depth = 99")
    expected = src.replace(marker, f"max_search_depth = {depth}")
    cfg = cwd_path / f"config_d{depth}.toml"
    if not cfg.exists():
        # 先完整写入临时文件，再以硬链接原子发布，避免并发 worker 读到半份配置。
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cwd_path,
                                         prefix=".depth-config-", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(expected)
        try:
            try:
                os.link(tmp_path, cfg)
            except FileExistsError:
                pass
        finally:
            tmp_path.unlink()
    if cfg.read_text(encoding="utf-8") != expected:
        raise ValueError(f"{cfg} 与基础配置不一致，拒绝覆盖或使用")
    return cfg


def parse_move(line: str) -> Optional[Move]:
    parts = line.split(",")
    if len(parts) != 2:
        return None
    a, b = parts[0].strip(), parts[1].strip()
    if not (a.isdigit() and b.isdigit()):
        return None
    r, c = int(a), int(b)
    if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
        return (r, c)
    return None


def parse_eval(lines: Iterable[str]) -> Optional[float]:
    """从 MESSAGE Depth ... | Eval NNN | ... 中取最后一个 Eval。"""
    val = None
    for ln in lines:
        if "Eval" not in ln:
            continue
        for tok in ln.split("|"):
            tok = tok.strip()
            if tok.startswith("Eval"):
                try:
                    val = float(tok.split()[1])
                except (IndexError, ValueError):
                    pass
    return val


def parse_reported_depth(lines: Iterable[str]) -> Optional[int]:
    """最后一次日志报告的主搜索深度；即时返回等情况可能没有日志。"""
    depth = None
    for line in lines:
        match = re.search(r"\bDepth\s+(\d+)(?:-\d+)?", line)
        if match:
            depth = int(match.group(1))
    return depth


def parse_nbest(lines: Iterable[str], n: int):
    """解析 YXNBEST 输出 -> [(move, score), ...]

    行格式：MESSAGE (1) -415 | 2-4 | I10 G8 F8
    最佳线用的是字母坐标（列字母+行数字），但首手在 BOARD 之后引擎也会单独给出；
    这里只取评分，走法从最佳线的首手解析。
    """
    out = []
    for ln in lines:
        if not ln.startswith("MESSAGE ("):
            continue
        try:
            rest = ln.split(")", 1)[1].strip()
            score_part, depth_part, line_part = [p.strip() for p in rest.split("|")]
            score = float(score_part)
        except (IndexError, ValueError):
            continue
        out.append((score, line_part))
        if len(out) >= n:
            break
    return out


def letters_to_move(token: str) -> Optional[Move]:
    """'I10' 这类字母坐标 -> (row, col)。列字母 A..O -> 0..14，行号 1..15。"""
    token = token.strip()
    if len(token) < 2:
        return None
    col = ord(token[0].upper()) - ord("A")
    try:
        row = int(token[1:]) - 1
    except ValueError:
        return None
    if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
        return (row, col)
    return None


def board_to_stones(board: np.ndarray, history: Optional[Sequence[Move]] = None) -> List[Stone]:
    """board[15,15] -> 引擎需要的落子序列 [(move, color), ...]。

    若给出 history（按顺序的落子坐标），按 history 还原顺序；
    否则按行优先扫描（顺序可能不符合实际对局，只适合不依赖手数的分析）。
    """
    if history is not None:
        stones = []
        for i, (r, c) in enumerate(history):
            color = int(board[r, c])
            if color != EMPTY:
                stones.append(((r, c), color))
        return stones
    stones = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            color = int(board[r, c])
            if color != EMPTY:
                stones.append(((r, c), color))
    return stones


class RapfiEngine:
    """Rapfi 常驻进程封装（Gomocup 协议）。

    要点：
      - 后台线程读 stdout 入队列，避免 select/readline 阻塞问题；
      - 每条命令都带超时，超时返回 None 而不是挂死；
      - 一个进程内连续处理多个局面，避免反复启动。
    """

    def __init__(self, engine_path: str = DEFAULT_ENGINE, cwd: str = DEFAULT_CWD,
                 timeout_turn: int = 100, threads: int = 2,
                 max_memory_mb: int = 256, startup_timeout: float = 30.0,
                 depth: Optional[int] = None,
                 max_nodes: Optional[int] = None, search_timeout: float = 10.0):
        """可选深度或节点上限；单线程和清表改善复现性，但不保证完全确定。

        深度是上限而不是必达层数。search_timeout 是客户端等待上限；深度
        模式超时后抛异常，调用方应丢弃未完成对局并重启引擎。
        """
        if search_timeout <= 0:
            raise ValueError("search_timeout 必须大于 0")
        self.depth = depth
        self.max_nodes = max_nodes
        self.search_timeout = search_timeout
        if max_nodes is not None:
            threads = 1
            timeout_turn = max(timeout_turn, 100000)   # 时间不成为约束
        cmd = [engine_path]
        if depth is not None:
            cfg = prepare_depth_config(cwd, depth)
            cmd.append(f"--config={cfg.name}")
            threads = 1                 # 并行搜索不可复现
            timeout_turn = max(timeout_turn, 100000)   # 时间不成为约束
        elif timeout_turn < 100:
            raise ValueError("timeout_turn < 100 会让引擎退化为不搜索（见 docs/RAPFI.md）")

        self.p = subprocess.Popen(
            cmd, cwd=cwd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._q: "queue.Queue[str]" = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        self._send("START 15")
        self._wait(lambda l: l.startswith("OK"), startup_timeout)
        self._send(f"INFO thread_num {threads}")
        self._send(f"INFO timeout_turn {timeout_turn}")
        self._send(f"INFO max_memory {max_memory_mb}")
        if max_nodes is not None:
            self._send(f"INFO max_node {max_nodes}")
        # 每个 INFO 回一个 OK（部分版本合并），宽松处理
        self._drain(0.3)

    # ---------- 低层 I/O ----------

    def _read_loop(self):
        for line in self.p.stdout:
            self._q.put(line.rstrip("\n"))

    def _send(self, line: str):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _wait(self, pred, timeout: float):
        """读到满足 pred 的行为止，返回 (lines, last)。超时返回 (lines, None)。"""
        t0 = time.time()
        lines: List[str] = []
        while True:
            left = timeout - (time.time() - t0)
            if left <= 0:
                return lines, None
            try:
                ln = self._q.get(timeout=left)
            except queue.Empty:
                return lines, None
            ln = ln.strip()
            if not ln:
                continue
            lines.append(ln)
            if pred(ln):
                return lines, ln

    def _drain(self, timeout: float):
        """丢弃当前队列里的残留消息。"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                self._q.get(timeout=0.02)
            except queue.Empty:
                return

    # ---------- 协议命令 ----------

    def clear_hash(self, timeout: float = 10.0):
        """清空置换表；没有收到回执时不继续搜索。"""
        self._send("YXHASHCLEAR")
        _, reply = self._wait(lambda l: "Transposition table cleared" in l, timeout)
        if reply is None:
            raise TimeoutError("等待 Rapfi 清空置换表回执超时")

    def best_move(self, stones: Sequence[Stone], timeout: Optional[float] = None):
        """摆局面并请求一手。返回 (move, lines)。"""
        if timeout is None:
            timeout = self.search_timeout
        if self.depth is not None or self.max_nodes is not None:
            self.clear_hash()
        self._send("BOARD")
        for (r, c), color in stones:
            self._send(f"{r},{c},{color}")
        self._send("DONE")
        lines, last = self._wait(lambda l: parse_move(l) is not None, timeout)
        if last is None and self.depth is not None:
            raise TimeoutError(f"Rapfi 深度 {self.depth} 搜索超时（{timeout}s）")
        return (parse_move(last) if last else None), lines

    def nbest(self, n: int = 4, timeout: float = 10.0):
        """请求 top-n 候选（需紧接在 best_move 之后）。返回 [(score, move), ...]。"""
        self._send("YXNBEST")
        self._send(str(n))
        lines, _ = self._wait(
            lambda l: l.startswith("MESSAGE (") and f"({n})" in l, timeout)
        raw = parse_nbest(lines, n)
        out = []
        for score, line_part in raw:
            first = line_part.split()[0] if line_part.split() else ""
            mv = letters_to_move(first)
            out.append((score, mv))
        return out

    def analyze(self, stones: Sequence[Stone], top_k: int = 0,
                timeout: Optional[float] = None) -> dict:
        """完整分析一个局面。

        返回 dict:
          best        : 引擎首选 (r,c)
          raw_eval    : 引擎估值（当前行棋方视角，内部单位）
          value       : tanh(raw_eval / VALUE_SCALE)，[-1,1]
          policy      : 225 维分布（主搜索 one-hot；top_k>0 时做软化实验，见下）

        标签策略说明（详见 docs/RAPFI.md）：
          YXNBEST 是浅层多步分析，与主搜索的最佳手不一致（实测同一局面两次搜索
          结果都不同，且候选里不含主搜索的首选），因此默认不做分布软化，
          直接用主搜索的一手做 one-hot —— 信号质量更高、成本只有一半。
          top_k>0 仅保留为实验开关，不建议用于正式数据。
        """
        start = time.monotonic()
        best, lines = self.best_move(stones, timeout=timeout)
        search_seconds = time.monotonic() - start
        raw_eval = parse_eval(lines)

        policy = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=np.float32)
        candidates = []
        if best is not None:
            policy[best[0] * BOARD_SIZE + best[1]] = 1.0

        if top_k and top_k > 0 and best is not None:
            candidates = self.nbest(top_k, timeout=timeout or self.search_timeout)
            scores = [(s, m) for s, m in candidates if m is not None]
            if len(scores) >= 2:
                arr = np.array([s for s, _ in scores], dtype=np.float64)
                probs = np.exp((arr - arr.max()) / DIST_TEMPERATURE)
                probs /= probs.sum()
                mixed = np.zeros_like(policy)
                for (_, mv), p in zip(scores, probs):
                    mixed[mv[0] * BOARD_SIZE + mv[1]] = float(p)
                # 与主搜索一手混合，避免丢掉强搜索结论
                policy = 0.5 * policy + 0.5 * mixed

        value = 0.0 if raw_eval is None else float(np.tanh(raw_eval / VALUE_SCALE))
        return {
            "best": best,
            "raw_eval": raw_eval,
            "value": value,
            "policy": policy,
            "candidates": candidates,
            "reported_depth": parse_reported_depth(lines),
            "search_seconds": search_seconds,
        }

    def close(self):
        try:
            self._send("END")
        except (BrokenPipeError, ValueError):
            pass
        self.p.terminate()
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RapfiTeacher:
    """高层接口：局面标注 + 自对弈产局。"""

    def __init__(self, engine_path: str = DEFAULT_ENGINE, cwd: str = DEFAULT_CWD,
                 timeout_turn: int = 100, threads: int = 2,
                 depth: Optional[int] = None,
                 max_nodes: Optional[int] = None, search_timeout: float = 10.0):
        self.engine = RapfiEngine(engine_path, cwd, timeout_turn, threads,
                                  depth=depth, max_nodes=max_nodes,
                                  search_timeout=search_timeout)

    def annotate(self, board: np.ndarray, history: Sequence[Move],
                 top_k: int = 0) -> dict:
        """标注单个局面（需历史落子顺序，用于还原引擎内部状态）。"""
        stones = board_to_stones(board, history)
        return self.engine.analyze(stones, top_k=top_k)

    def selfplay_game(self, max_moves: int = 80, first_move: Move = (7, 7),
                      top_k: int = 0, opening: Optional[Sequence[Move]] = None) -> dict:
        """引擎自对弈一局（双方都由同一引擎决策）。

        返回 dict:
          history : [(r,c), ...]            落子顺序
          boards  : [board[15,15], ...]     每个局面（未落子前）
          colors  : [1/2, ...]              每个局面的行棋方
          policies: [225 维 one-hot, ...]   每个局面的落子标签
          values  : [float, ...]            每个局面的终局价值（+1 行棋方胜）
          winner  : 1/2/0
          eval    : 最后一步的引擎估值（可作过程价值信号）

        top_k>0 时对每个局面额外调用 YXNBEST 软化（成本翻倍，实验用）。
        """
        stones: List[Stone] = []
        boards, colors, policies, evals = [], [], [], []
        reported_depths, search_seconds = [], []
        moves: List[Move] = []
        last_eval = None
        board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        color = BLACK

        # 开局：opening 给出多手随机落子序列（黑先），否则用固定首手
        if opening:
            for (r, c) in opening:
                if board[r, c] != EMPTY:
                    continue
                board[r, c] = color
                stones.append(((r, c), color))
                moves.append((r, c))
                color = WHITE if color == BLACK else BLACK
        elif first_move is not None:
            r, c = first_move
            board[r, c] = color
            stones.append(((r, c), color))
            moves.append((r, c))
            color = WHITE

        winner = 0
        termination = "max_moves"
        for _ in range(max_moves - len(moves)):
            info = self.engine.analyze(stones, top_k=top_k)
            mv = info["best"]
            if mv is None:
                termination = "no_move"
                break
            r, c = mv
            if board[r, c] != EMPTY:
                termination = "occupied_move"
                break                      # 引擎给了非法手，防御性退出

            boards.append(board.copy())
            colors.append(color)
            policies.append(info["policy"])
            evals.append(0.0 if info["raw_eval"] is None else float(info["raw_eval"]))
            reported_depths.append(info["reported_depth"] if info["reported_depth"] is not None else -1)
            search_seconds.append(info["search_seconds"])
            last_eval = info["raw_eval"]

            board[r, c] = color
            stones.append(((r, c), color))
            moves.append((r, c))
            if _is_win(board, r, c):
                winner = color
                termination = "win"
                break
            color = WHITE if color == BLACK else BLACK

        # 用终局结果回填价值（行棋方视角）
        values = []
        for col in colors:
            if winner == 0:
                values.append(0.0)
            else:
                values.append(1.0 if winner == col else -1.0)

        return {
            "history": moves,
            "moves": moves,
            "boards": boards,
            "colors": colors,
            "policies": policies,
            "evals": evals,
            "reported_depths": reported_depths,
            "search_seconds": search_seconds,
            "values": values,
            "winner": winner,
            "termination": termination,
            "eval": last_eval,
        }

    def close(self):
        self.engine.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _is_win(board: np.ndarray, r: int, c: int) -> bool:
    color = int(board[r, c])
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for sign in (1, -1):
            rr, cc = r + dr * sign, c + dc * sign
            while 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == color:
                n += 1
                rr += dr * sign
                cc += dc * sign
        if n >= 5:
            return True
    return False
