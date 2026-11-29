"""启发式对手：能赢就赢 → 能堵就堵 → 棋型打分（带中心偏好）。"""
from game.constants import BOARD_SIZE
from game.rules import check_win
from .base import Player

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


def _candidates(state, radius=2):
    """候选点：已有棋子周围 radius 格内的空点；空盘时返回中心点。"""
    board = state.board
    if not state.history:
        return [(BOARD_SIZE // 2, BOARD_SIZE // 2)]
    cand = set()
    for r, c, _ in state.history:
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r + dr, c + dc
                if (0 <= rr < BOARD_SIZE and 0 <= cc < BOARD_SIZE
                        and board[rr, cc] == 0):
                    cand.add((rr, cc))
    return sorted(cand) if cand else state.legal_moves()


class HeuristicPlayer(Player):
    name = "heuristic"

    def choose(self, state):
        # 试探性落子只在副本上做，不改写 GameState（它是可共享的值对象）
        board = state.board.copy()
        me = state.player
        opp = 3 - me
        moves = _candidates(state)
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
