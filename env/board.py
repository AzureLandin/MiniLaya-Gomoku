"""五子棋棋盘环境：状态表示、落子、胜负判定。

棋盘约定：15×15，int8 数组
  0 = 空, 1 = 黑, 2 = 白
"""
import numpy as np

BOARD_SIZE = 15
EMPTY, BLACK, WHITE = 0, 1, 2


class GomokuBoard:
    def __init__(self, use_forbidden: bool = True):
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.current_player = BLACK  # 黑先
        self.move_history = []       # [(row, col, player), ...]
        self.winner = EMPTY          # 0=未分胜负, 1=黑胜, 2=白胜, 3=禁手判负(黑负)
        self.use_forbidden = use_forbidden

    def copy(self):
        new = GomokuBoard(self.use_forbidden)
        new.board = self.board.copy()
        new.current_player = self.current_player
        new.move_history = list(self.move_history)
        new.winner = self.winner
        return new

    def is_game_over(self):
        return self.winner != EMPTY or len(self.move_history) >= BOARD_SIZE * BOARD_SIZE

    def play(self, row, col):
        """落子。返回是否成功。黑方禁手点拒绝落子（由调用方先查 legal_mask）。"""
        if self.is_game_over() or self.board[row, col] != EMPTY:
            return False
        if self.use_forbidden and self.current_player == BLACK:
            from env.forbidden import is_forbidden
            if is_forbidden(self.board, row, col):
                return False
        self.board[row, col] = self.current_player
        self.move_history.append((row, col, self.current_player))
        if self._check_win(row, col):
            self.winner = self.current_player
        self.current_player = WHITE if self.current_player == BLACK else BLACK
        return True

    def undo(self):
        if not self.move_history:
            return
        r, c, p = self.move_history.pop()
        self.board[r, c] = EMPTY
        self.current_player = p
        self.winner = EMPTY

    def _check_win(self, row, col):
        """检查最后落在 (row,col) 的子是否形成五连。"""
        color = self.board[row, col]
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            count = 1
            for sign in (1, -1):
                r, c = row + dr * sign, col + dc * sign
                while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and self.board[r, c] == color:
                    count += 1
                    r += dr * sign
                    c += dc * sign
            if count >= 5:
                return True
        return False

    def legal_moves(self):
        """返回所有合法落子点列表 [(r,c), ...]。含禁手排除。"""
        empties = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
                   if self.board[r, c] == EMPTY]
        if self.use_forbidden and self.current_player == BLACK:
            from env.forbidden import is_forbidden
            empties = [(r, c) for r, c in empties
                       if not is_forbidden(self.board, r, c)]
        return empties

    def legal_mask(self):
        """返回 225 维 bool 掩码，True=合法。"""
        mask = np.zeros(BOARD_SIZE * BOARD_SIZE, dtype=bool)
        for r, c in self.legal_moves():
            mask[r * BOARD_SIZE + c] = True
        return mask

    def to_tensor(self):
        """返回 (15,15) int8 输入张量（从当前行棋方视角可选做颜色翻转）。"""
        # TODO: 是否统一为"当前方=1"视角，待训练时确定
        return self.board.copy()
