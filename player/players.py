"""四类 AI 走子策略（按由弱到强排列）：随机、启发式、模型直出、MCTS 搜索。

所有类统一提供 choose(game) 方法：读取对局状态，返回合法落子 (row, col) 或 None。
"""
import numpy as np
import torch

from game.rules import BOARD_SIZE, DIRS, EMPTY, check_win, in_bounds, opponent
from mcts.search import MCTS
from model.transform import encode_game

PATTERN_WEIGHT = {
    1: 1,
    2: 10,
    3: 100,
    4: 10000,
    5: 1000000,
}


class RandomPlayer:
    """随机合法落子对手（基线对比用）。"""

    name = "random"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def choose(self, game):
        if game.is_over():
            return None
        moves = game.legal_moves()
        if not moves:
            return None
        index = int(self.rng.integers(len(moves)))
        return moves[index]


def _would_win(board, row, col, color):
    """检查若在空点 (row, col) 落 color 子是否直接五连获胜。"""
    placed = board.copy()
    placed[row, col] = color
    return check_win(placed, row, col)


def _line_score(board, row, col, color):
    """估算 color 棋子在 (row, col) 落子后的四方向棋型总分。"""
    total = 0.0
    for dr, dc in DIRS:
        count = 1
        open_ends = 0
        for sign in (1, -1):
            r = row + dr * sign
            c = col + dc * sign
            while in_bounds(r, c) and board[r, c] == color:
                count += 1
                r += dr * sign
                c += dc * sign
            if in_bounds(r, c) and board[r, c] == EMPTY:
                open_ends += 1

        score = float(PATTERN_WEIGHT.get(count, PATTERN_WEIGHT[5]))
        if count < 5 and open_ends == 0:
            score *= 0.1
        elif count < 5 and open_ends == 1:
            score *= 0.6
        total += score
    return total


def _candidate_moves(game, radius=2):
    """收集已有棋子周围 radius 格内的合法空点；空盘时返回天元。"""
    if not game.history:
        center = BOARD_SIZE // 2
        if game.move_is_legal(center, center):
            return [(center, center)]

    candidates = set()
    for r, c, _ in game.history:
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr = r + dr
                nc = c + dc
                if game.move_is_legal(nr, nc):
                    candidates.add((nr, nc))

    if candidates:
        return sorted(candidates)
    return game.legal_moves()


class HeuristicPlayer:
    """启发式对手：能赢直接落子 -> 必堵对手成五 -> 按棋型与中心距离打分。"""

    name = "heuristic"

    def choose(self, game):
        if game.is_over():
            return None

        moves = _candidate_moves(game)
        if not moves:
            return None

        board = game.board
        me = game.current_player
        opp = opponent(me)

        # 1. 若有直接成五的点，立即取胜
        for row, col in moves:
            if _would_win(board, row, col, me):
                return (row, col)

        # 2. 若对手下一步能成五，必须防守
        for row, col in moves:
            if _would_win(board, row, col, opp):
                return (row, col)

        # 3. 综合己方进攻分、防守分与中心偏好评分
        center = (BOARD_SIZE - 1) / 2
        best_move = moves[0]
        best_score = -1e9
        for row, col in moves:
            attack = _line_score(board, row, col, me)
            defense = _line_score(board, row, col, opp)
            center_dist = abs(row - center) + abs(col - center)
            score = attack + 0.9 * defense - 0.5 * center_dist
            if score > best_score:
                best_score = score
                best_move = (row, col)
        return best_move


class ModelPlayer:
    """神经网络直出对手：局面视角编码 -> 前向推理 -> 选最大概率或采样落子。"""

    name = "model"

    def __init__(self, model, device, temperature=0.0):
        self.model = model
        self.device = device
        self.temperature = temperature

    def choose(self, game):
        if game.is_over():
            return None

        legal_mask = game.legal_mask()
        if not legal_mask.any():
            return None

        board, legal = encode_game(game, legal_mask)
        board = board.to(self.device)
        legal = legal.to(self.device)
        with torch.no_grad():
            logits, _, _ = self.model(board, legal_mask=legal)

        if self.temperature <= 0:
            action = int(logits.argmax(dim=-1).item())
        else:
            probs = torch.softmax(logits / self.temperature, dim=-1)
            action = int(torch.multinomial(probs[0], num_samples=1).item())

        row = action // BOARD_SIZE
        col = action % BOARD_SIZE
        return (row, col)


class MCTSPlayer:
    """MCTS 推理增强对手：用蒙特卡洛树搜索增强神经网络决策。"""

    name = "mcts"

    def __init__(self, model, device, n_simulations=200, c_puct=1.5, temperature=0.0):
        self.mcts = MCTS(model, device, c_puct=c_puct, n_simulations=n_simulations)
        self.temperature = temperature

    def choose(self, game):
        return self.mcts.best_move(game, temperature=self.temperature)
