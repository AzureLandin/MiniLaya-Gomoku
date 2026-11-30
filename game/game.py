"""五子棋唯一对局类 Game 与终端文本棋盘渲染。"""
import numpy as np

from game.forbidden import is_forbidden
from game.rules import BOARD_SIZE, EMPTY, BLACK, WHITE, in_bounds, opponent, check_win

SYMBOLS = {
    EMPTY: ".",
    BLACK: "X",
    WHITE: "O",
}


class Game:
    """管理一整局五子棋的棋盘、当前行棋方、落子历史、胜负与悔棋。"""

    def __init__(self, use_forbidden=True):
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.current_player = BLACK
        self.winner = EMPTY
        self.history = []
        self.use_forbidden = use_forbidden

    def copy(self):
        """深拷贝当前对局，供 MCTS 树搜索安全模拟后续着法。"""
        cloned = Game(use_forbidden=self.use_forbidden)
        cloned.board = self.board.copy()
        cloned.current_player = self.current_player
        cloned.winner = self.winner
        cloned.history = list(self.history)
        return cloned

    def is_over(self):
        """胜负已分或棋盘下满时返回 True。"""
        return self.winner != EMPTY or len(self.history) >= BOARD_SIZE * BOARD_SIZE

    def move_is_legal(self, row, col):
        """判断当前行棋方在 (row, col) 落子是否合法。"""
        if not in_bounds(row, col):
            return False
        if self.board[row, col] != EMPTY:
            return False
        if self.use_forbidden and self.current_player == BLACK:
            if is_forbidden(self.board, row, col):
                return False
        return True

    def legal_moves(self):
        """按行优先顺序列出当前所有合法落子坐标 [(row, col), ...]。"""
        moves = []
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                if self.move_is_legal(row, col):
                    moves.append((row, col))
        return moves

    def legal_mask(self):
        """返回长度为 225 的布尔掩码，True 表示对应格子允许落子。"""
        mask = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=bool)
        for row, col in self.legal_moves():
            mask[row * BOARD_SIZE + col] = True
        return mask

    def play(self, row, col):
        """尝试在 (row, col) 落子；成功推进回合返回 True，非法或已结束返回 False。"""
        if self.is_over() or not self.move_is_legal(row, col):
            return False

        self.board[row, col] = self.current_player
        self.history.append((row, col, self.current_player))

        if check_win(self.board, row, col):
            self.winner = self.current_player
        self.current_player = opponent(self.current_player)
        return True

    def undo(self, steps=1):
        """回退指定步数，返回实际回退的手数。"""
        undone = 0
        for _ in range(max(0, steps)):
            if not self.history:
                break
            row, col, prev_player = self.history.pop()
            self.board[row, col] = EMPTY
            self.current_player = prev_player
            self.winner = EMPTY
            undone += 1
        return undone

    def undo_to(self, player):
        """悔棋到轮到 player 行棋为止，返回实际回退的手数。"""
        total_moves = len(self.history)
        if self.current_player == player:
            steps = min(2, total_moves)
        else:
            steps = min(1, total_moves)
        return self.undo(steps)

    def result(self):
        """返回对局结果字符串：'black' / 'white' / 'draw' / 'pending'。"""
        if self.winner == BLACK:
            return "black"
        if self.winner == WHITE:
            return "white"
        if self.is_over():
            return "draw"
        return "pending"

    def snapshot(self):
        """导出前端渲染所需的 JSON 友好字典。"""
        if self.history:
            last_row, last_col, _ = self.history[-1]
            last_move = [last_row, last_col]
        else:
            last_move = None

        return {
            "board": self.board.tolist(),
            "current_player": int(self.current_player),
            "winner": int(self.winner),
            "over": bool(self.is_over()),
            "result": self.result(),
            "last_move": last_move,
            "moves": len(self.history),
        }


def render_text(board):
    """将 15×15 棋盘格式化为带行列坐标的终端文本。"""
    header = "   "
    for col in range(BOARD_SIZE):
        header += f" {col:2d}"
    lines = [header]

    for row in range(BOARD_SIZE):
        row_cells = []
        for col in range(BOARD_SIZE):
            stone = int(board[row, col])
            row_cells.append(f"{SYMBOLS[stone]:>2}")
        lines.append(f"{row:2d} " + " ".join(row_cells))
    return "\n".join(lines)
