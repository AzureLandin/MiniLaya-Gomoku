"""对弈评估：模型 vs 随机 / 启发式 / Rapfi / 其他模型 checkpoint。"""
import numpy as np
import torch

from game.constants import BOARD_SIZE, EMPTY, BLACK, WHITE
from game.game import Game
from game.rules import check_win
from data.dataset import to_perspective


def model_move(model, env, device, temperature=0.0):
    """模型选一手：argmax(temperature=0) 或按分布采样。

    输入做视角归一化（ISSUE-003）：我方=1，对方=2。
    """
    board_np = to_perspective(env.board, env.current_player)
    board = torch.from_numpy(board_np.astype(np.int64))[None].to(device)
    legal = torch.from_numpy(env.legal_mask()[None]).to(device)
    logits, _, _ = model(board, legal_mask=legal)
    if temperature == 0:
        idx = logits.argmax(-1).item()
    else:
        probs = torch.softmax(logits / temperature, dim=-1)
        idx = torch.multinomial(probs[0], 1).item()
    return divmod(idx, BOARD_SIZE)


def random_move(env, rng):
    moves = env.legal_moves()
    return moves[rng.integers(len(moves))]


DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))
PATTERN_WEIGHT = {1: 1, 2: 10, 3: 100, 4: 10000, 5: 1000000}


def _line_score(board, r, c, color):
    """在 (r,c) 试落 color 后，四方向的最长连子得分（考虑活/眠）。"""
    total = 0
    for dr, dc in DIRS:
        n = 1
        open_ends = 0
        for sign in (1, -1):
            rr, cc = r + dr * sign, c + dc * sign
            while 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == color:
                n += 1
                rr += dr * sign
                cc += dc * sign
            if 0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE and board[rr, cc] == 0:
                open_ends += 1
        base = PATTERN_WEIGHT.get(n, PATTERN_WEIGHT[5])
        if n < 5 and open_ends == 0:
            base *= 0.1          # 两头被堵：眠型
        elif n < 5 and open_ends == 1:
            base *= 0.6
        total += base
    return total


def _candidates(env, radius=2):
    """候选点：已有棋子周围 radius 格内的空点；空盘时返回中心点。"""
    board = env.board
    if not env.move_history:
        return [(BOARD_SIZE // 2, BOARD_SIZE // 2)]
    cand = set()
    for r, c, _ in env.move_history:
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r + dr, c + dc
                if (0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE
                        and board[rr, cc] == 0):
                    cand.add((rr, cc))
    return sorted(cand) if cand else env.legal_moves()


def heuristic_move(env):
    """启发式对手：能赢就赢 → 能堵就堵 → 否则按棋型打分（带中心偏好）。"""
    board = env.board
    me = env.current_player
    opp = 3 - me
    moves = _candidates(env)
    if not moves:
        return None

    # 1. 直接取胜
    for r, c in moves:
        board[r, c] = me
        win = check_win(board, r, c)
        board[r, c] = 0
        if win:
            return (r, c)

    # 2. 堵对手的成五点
    for r, c in moves:
        board[r, c] = opp
        win = check_win(board, r, c)
        board[r, c] = 0
        if win:
            return (r, c)

    # 3. 棋型打分（攻守加权 + 中心偏好）
    center = (BOARD_SIZE - 1) / 2
    best, best_s = moves[0], -1e9
    for r, c in moves:
        s = (_line_score(board, r, c, me)
             + 0.9 * _line_score(board, r, c, opp)
             - 0.5 * (abs(r - center) + abs(c - center)))
        if s > best_s:
            best, best_s = (r, c), s
    return best


def play_match(model, device, opponent="random", n_games=100, model_first=True):
    """模型 vs 对手，返回胜率。opponent: 'random' | 'heuristic' | callable(env)->(r,c)"""
    rng = np.random.default_rng()
    wins = draws = 0
    for _ in range(n_games):
        env = Game()
        model_color = BLACK if model_first else WHITE
        while not env.is_game_over():
            if env.current_player == model_color:
                r, c = model_move(model, env, device)
            else:
                if opponent == "random":
                    r, c = random_move(env, rng)
                elif opponent == "heuristic":
                    r, c = heuristic_move(env)
                elif callable(opponent):
                    r, c = opponent(env)
                else:
                    raise ValueError(opponent)
            if not env.play(r, c):
                break          # 非法/禁手：视为无法继续

        if env.winner == model_color:
            wins += 1
        elif env.winner == 0 or env.winner not in (BLACK, WHITE):
            draws += 1
    return wins / n_games, draws / n_games
